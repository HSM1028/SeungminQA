"""engage_enemy·enemy_engageable 잎(mission_combat) 시험. 카드·입력·사건 전달은 모두 가짜다.

가장 중요한 시험은 안전 규칙이다: 발사(fire_key)는 obs.signals.combat이 True 그 자체이고 게임 화면일 때만 나간다.
"""
import copy
import unittest
from pathlib import Path

from agent.bt import TickContext, load_tree
from agent.bt.registry import Registry
from agent.contracts import Belief, Blackboard, Observation, Status
from agent.runtime import trees
from agent.runtime.leaves import look_units
from agent.runtime.mission_combat import (CHEVRON_HIT_MS, CYAN_GRACE_MS, CYAN_HOLD_MS, EngageChevron, EngageEnemy, chevron_engageable,
                                          cover_turn_ready,
                                          enemy_engageable, pitch_restore_pending, register_combat_leaves, restore_pitch,
                                          turn_to_cover, RETICLE_STREAK, fire_reticle_red, reticle_red_ready)
from agent.runtime.mission_monitor import MissionMonitor
from agent.world.gamecard import GameCard

S, F, R = Status.SUCCESS, Status.FAILURE, Status.RUNNING
MS = 1_000_000
GAMES = Path(__file__).resolve().parents[2] / 'games'
FIRE = 'mouse_left'
MISSING = object()

COMBAT = {'fire_key': FIRE, 'fire_ms': 80, 'fire_interval_ms': 250, 'align_deg': 2.0, 'turn_gain': 0.7,
          'pitch_scale': 1.0, 'max_pitch_deg': 20, 'engage_ms': 1500, 'yield_ms': 2500, 'lost_ms': 500}
CLASSES = {'play': 'gameplay', 'menu': 'menu', 'dialog': 'dialog', 'forbid': 'forbidden', 'dying': 'dead'}


class FakeCard:
    def __init__(self, combat=None, mission=True, enemy_marker=True, combat_hud=True, units_per_degree=10, **over) -> None:
        section = dict(COMBAT, **over) if combat is None else combat
        self._mission = {'combat': section} if mission else None
        self._enemy_marker = {'hfov_deg': 80} if enemy_marker else None
        self._combat_hud = {'checks': []} if combat_hud else None
        self._controls = {'look': {'units_per_degree': units_per_degree}, 'forward': {'key': 'w'}}

    def mission(self):
        return copy.deepcopy(self._mission)

    def enemy_marker(self):
        return self._enemy_marker

    def combat_hud(self):
        return self._combat_hud

    def control(self, name):
        return self._controls.get(name)

    def state_class(self, state):
        return CLASSES.get(state, 'unknown')


class Rig:
    """가짜 ctx 하나를 들고 있다. observe가 관측을 새로 올리고, tick이 잎을 한 번 돌려 그 틱에 보낸 의도를 준다.

    rig 자체가 Actuator다. last_look_ns는 track_look이 켜졌을 때만 move를 보낸 시각으로 갱신한다.
    """

    def __init__(self, card=None, track_look=False) -> None:
        self.card = card or FakeCard()
        self.leaf = EngageEnemy()
        self.bb = Blackboard()
        self.bb.set('belief', Belief('play', 'gameplay', 0, 1, 1.0))
        self.bb.set('frame_age_ms', 0)             # 프레임이 신선하다(루트 blind 기준 200 ms 이하)
        self.sent, self.all_sent, self.events = [], [], []
        self.refuse = set()
        self.fail_move_at = None                   # 이 번째(1부터) move를 거절한다. moves_seen을 0으로 두고 센다
        self.moves_seen = 0
        self.frame, self.t_ms = 0, 0
        self.track_look = track_look
        if track_look:
            self.last_look_ns = None
        self.fired_when = []                       # 발사 의도를 보낸 순간의 (combat 신호, 믿음 부류, forbidden)

    def make_ctx(self) -> TickContext:
        return TickContext(bb=self.bb, snap=self.bb.snapshot(), now_ns=int(self.t_ms * MS), actuator=self,
                           emit=lambda src, kind, data: self.events.append((src, kind, dict(data))),
                           services={'card': self.card})

    # Actuator
    def send(self, intent) -> bool:
        self.sent.append(intent)
        self.all_sent.append(intent)
        if intent.kind == 'tap':
            obs = self.bb.get('obs')
            self.fired_when.append((getattr(obs, 'signals', {}).get('combat', MISSING),
                                    self.bb.get('belief').state_class, self.bb.get('forbidden')))
        if self.track_look and intent.kind == 'move':
            self.last_look_ns = int(self.t_ms * MS)
        if intent.kind == 'move' and self.fail_move_at is not None:
            self.moves_seen += 1
            if self.moves_seen == self.fail_move_at:
                return False
        return intent.kind not in self.refuse

    def observe(self, dt_ms=100, state='play', **sig) -> None:
        self.frame += 1
        self.advance(dt_ms)
        signals = {'combat': True, 'enemy_seen': True, 'enemy_yaw': 0.0, 'enemy_pitch': 0.0, 'enemy_count': 1}
        for name, value in sig.items():
            if value is MISSING:
                signals.pop(name, None)
            else:
                signals[name] = value
        self.bb.set('obs', Observation(int(self.t_ms * MS), self.frame, state, 1.0, signals))

    def advance(self, dt_ms) -> None:
        self.t_ms += dt_ms

    def set_class(self, cls) -> None:
        self.bb.set('belief', Belief('s', cls, 0, 1, 1.0))

    def begin(self) -> None:
        self.leaf.start(self.make_ctx())

    def ready(self, **sig) -> None:
        """0 ms에 관측 하나를 올리고 시작한다(시작 시각 0)."""
        self.observe(0, **sig)
        self.begin()

    def cond(self) -> bool:
        return enemy_engageable(self.make_ctx())

    def tick(self):
        self.sent.clear()
        status = self.leaf.tick(self.make_ctx())
        return status, list(self.sent)

    def step(self, dt_ms=100, **kw):
        self.observe(dt_ms, **kw)
        return self.tick()

    def halt(self) -> list:
        self.sent.clear()
        self.leaf.halt(self.make_ctx())
        return list(self.sent)

    def kinds(self, name):
        return [e for e in self.events if e[1] == name]

    def state(self) -> dict:
        return self.bb.get('combat_engage')


def taps(sent) -> list:
    return [i for i in sent if i.kind == 'tap']


def moves(sent) -> list:
    return [i for i in sent if i.kind == 'move']


def fire_intents(sent) -> list:
    return [i for i in sent if i.key == FIRE and i.kind in ('tap', 'hold')]


class RegistrationTest(unittest.TestCase):
    def test_registers_leaves(self):
        registry = Registry()
        register_combat_leaves(registry)
        self.assertIsNotNone(registry.get_condition('enemy_engageable'))
        spec = registry.get_action('engage_enemy')
        self.assertIsNotNone(spec)
        self.assertFalse(spec.instant)
        self.assertEqual(spec.required, frozenset())
        self.assertIs(spec.impl, EngageEnemy)
        self.assertIsNotNone(registry.get_condition('cover_turn_ready'))
        self.assertTrue(registry.get_action('turn_to_cover').instant)


class NeverFireWithoutCombatTest(unittest.TestCase):
    """안전 규칙: combat 신호가 True 그 자체가 아니면 어떤 틱에서도 쏘지 않는다."""

    def test_no_fire_when_combat_is_not_true(self):
        for combat in (False, MISSING, 1, 'True', None, 1.0):
            with self.subTest(combat=combat):
                rig = Rig()
                rig.observe(combat=combat)
                rig.begin()
                for _ in range(50):
                    rig.observe(combat=combat)           # 적이 한가운데 있다
                    self.assertFalse(rig.cond())
                    status, _ = rig.tick()
                    self.assertEqual(status, F)
                self.assertEqual(fire_intents(rig.all_sent), [])
                self.assertEqual(rig.all_sent, [])
                end = rig.kinds('engage_end')
                self.assertEqual(len(end), 1)
                self.assertEqual(end[0][2]['reason'], 'combat_off')
                self.assertEqual(end[0][2]['shots'], 0)

    def test_no_fire_outside_gameplay(self):
        def belief_menu(r): r.set_class('menu')
        def belief_dialog(r): r.set_class('dialog')
        def belief_forbidden(r): r.set_class('forbidden')
        def belief_unknown(r): r.set_class('unknown')
        def forbidden_flag(r): r.bb.set('forbidden', True)
        cases = [(belief_menu, {}), (belief_dialog, {}), (belief_forbidden, {}), (belief_unknown, {}),
                 (forbidden_flag, {}), (lambda r: None, {'state': 'menu'}), (lambda r: None, {'state': 'dialog'}),
                 (lambda r: None, {'state': 'zzz'})]
        for i, (setup, obs_kw) in enumerate(cases):
            with self.subTest(case=i):
                rig = Rig()
                setup(rig)
                rig.observe(**obs_kw)
                rig.begin()
                for _ in range(50):
                    rig.observe(**obs_kw)
                    self.assertFalse(rig.cond())
                    self.assertEqual(rig.tick()[0], F)
                self.assertEqual(rig.all_sent, [])

    def test_no_fire_without_observation(self):
        rig = Rig()
        rig.begin()
        self.assertFalse(rig.cond())
        self.assertEqual(rig.tick(), (F, []))

    def test_leaving_gameplay_mid_engagement_stops_firing(self):
        rig = Rig()
        rig.ready()
        rig.step()                                       # 쏜다
        self.assertEqual(len(fire_intents(rig.all_sent)), 1)
        rig.set_class('menu')
        status, sent = rig.step(dt_ms=400)
        self.assertEqual(status, F)
        self.assertEqual(fire_intents(sent), [])
        self.assertEqual(rig.kinds('engage_end')[0][2]['reason'], 'combat_off')

    def test_combat_turning_off_mid_engagement_stops_firing(self):
        rig = Rig()
        rig.ready()
        rig.step()
        status, sent = rig.step(dt_ms=400, combat=False)
        self.assertEqual(status, F)
        self.assertEqual(fire_intents(sent), [])
        self.assertEqual([(i.kind, i.key) for i in sent], [('release', FIRE)])   # 뗀다. 쏘지는 않는다
        self.assertEqual(rig.state()['reason'], 'combat_off')

    def test_every_tap_is_sent_only_while_combat_true_in_gameplay(self):
        rig = Rig(track_look=True)
        rig.ready()
        # combat을 켜고 끄고 화면 부류를 바꿔 가며 오래 돌린다. 끝난 잎은 새 인스턴스로 다시 시작한다
        for n in range(200):
            combat = (n // 3) % 3 != 0
            state = 'menu' if n % 17 == 5 else 'play'
            rig.observe(dt_ms=120, combat=combat if n % 11 else MISSING, state=state,
                        enemy_yaw=0.0 if n % 2 else 1.5, enemy_pitch=0.5)
            if not rig.cond():
                continue
            if not rig.leaf._active:
                rig.leaf = EngageEnemy()
                rig.begin()
            rig.tick()
        self.assertGreater(len(rig.fired_when), 0)
        for combat, cls, forbidden in rig.fired_when:
            self.assertIs(combat, True)
            self.assertEqual(cls, 'gameplay')
            self.assertFalse(forbidden)

    def test_movement_keys_are_never_pressed(self):
        rig = Rig()
        rig.ready()
        for n in range(30):
            rig.step(enemy_yaw=5.0 if n % 2 else 0.0, enemy_pitch=1.0)
        rig.halt()
        for i in rig.all_sent:
            self.assertIn(i.kind, ('tap', 'move', 'release'))
            if i.kind in ('tap', 'release'):
                self.assertEqual(i.key, FIRE)
            self.assertNotEqual(i.key, 'w')


class MissingSectionTest(unittest.TestCase):
    def check_off(self, card):
        rig = Rig(card)
        rig.observe()
        self.assertFalse(rig.cond())
        rig.begin()
        for _ in range(5):
            self.assertEqual(rig.step(), (F, []))
        self.assertEqual(rig.events, [])
        self.assertIsNone(rig.state())

    def test_no_mission(self):
        self.check_off(FakeCard(mission=False))

    def test_mission_without_combat_section(self):
        card = FakeCard()
        card._mission = {'prompt': {}}
        self.check_off(card)

    def test_no_enemy_marker_perception(self):
        self.check_off(FakeCard(enemy_marker=False))

    def test_no_combat_hud_perception(self):
        self.check_off(FakeCard(combat_hud=False))

    def test_bad_fire_key(self):
        for key in ('space', 'w', None, 5, ''):
            with self.subTest(key=key):
                self.check_off(FakeCard(fire_key=key))

    def test_fire_key_missing(self):
        section = dict(COMBAT)
        del section['fire_key']
        self.check_off(FakeCard(combat=section))

    def test_no_card(self):
        rig = Rig()
        rig.observe()
        ctx = rig.make_ctx()
        ctx.services.clear()
        self.assertFalse(enemy_engageable(ctx))
        rig.leaf.start(ctx)
        self.assertEqual(rig.leaf.tick(ctx), F)
        self.assertEqual(rig.sent, [])

    def test_card_without_methods(self):
        rig = Rig(object())
        rig.observe()
        self.assertFalse(rig.cond())
        rig.begin()
        self.assertEqual(rig.tick(), (F, []))


class FireAndTurnTest(unittest.TestCase):
    def rig(self, **kw):
        rig = Rig(FakeCard(**kw), track_look=kw.pop('track_look', False))
        rig.ready()
        return rig

    def test_aligned_taps_fire_key(self):
        rig = self.rig()
        status, sent = rig.step(enemy_yaw=1.0, enemy_pitch=-1.0)
        self.assertEqual(status, R)
        self.assertEqual(len(sent), 1)
        tap = sent[0]
        self.assertEqual((tap.kind, tap.key, tap.ms, tap.tag), ('tap', FIRE, 80, 'fire'))
        self.assertEqual(rig.state()['shots'], 1)

    def test_fire_ms_comes_from_card(self):
        rig = self.rig(fire_ms=120)
        self.assertEqual(rig.step()[1][0].ms, 120)

    def test_invalid_fire_ms_falls_back_to_default(self):
        for bad in (5, 7000, 'x', True, None):
            with self.subTest(bad=bad):
                rig = self.rig(fire_ms=bad)
                self.assertEqual(rig.step()[1][0].ms, 80)

    def test_align_boundary_is_inclusive(self):
        rig = self.rig()
        self.assertEqual(len(taps(rig.step(enemy_yaw=2.0, enemy_pitch=-2.0)[1])), 1)
        rig = self.rig()
        _, sent = rig.step(enemy_yaw=2.1, enemy_pitch=0.0)
        self.assertEqual(taps(sent), [])
        self.assertEqual(len(moves(sent)), 1)
        rig = self.rig()
        _, sent = rig.step(enemy_yaw=0.0, enemy_pitch=2.1)
        self.assertEqual(taps(sent), [])

    def test_fire_interval_is_respected(self):
        rig = self.rig()
        shot_times = []
        for _ in range(14):                                  # 100 ms 간격 관측, 간격 250 ms
            _, sent = rig.step()
            if taps(sent):
                shot_times.append(rig.t_ms)
        self.assertEqual(shot_times, [100, 400, 700, 1000, 1300])
        self.assertEqual(rig.state()['shots'], 5)

    def test_waiting_for_interval_sends_nothing(self):
        rig = self.rig()
        rig.step()
        self.assertEqual(rig.step(), (R, []))                # 정렬이라 돌지도 않는다
        self.assertEqual(rig.step(enemy_yaw=1.0), (R, []))

    def test_misaligned_turns_and_does_not_fire(self):
        rig = self.rig()
        status, sent = rig.step(enemy_yaw=10.0, enemy_pitch=5.0)
        self.assertEqual(status, R)
        self.assertEqual(taps(sent), [])
        self.assertEqual(len(sent), 1)
        look = sent[0]
        self.assertEqual((look.kind, look.tag), ('move', 'look'))
        self.assertEqual(look.dx, look_units(rig.card, 10.0 * 0.7))
        self.assertEqual(look.dy, int(round(look_units(rig.card, 5.0 * 0.7) * 1.0)))
        self.assertGreater(look.dx, 0)
        self.assertGreater(look.dy, 0)

    def test_negative_angles_turn_left_and_up(self):
        rig = self.rig()
        _, sent = rig.step(enemy_yaw=-8.0, enemy_pitch=-4.0)
        self.assertLess(sent[0].dx, 0)
        self.assertLess(sent[0].dy, 0)

    def test_pitch_scale_flips_vertical(self):
        rig = self.rig(pitch_scale=-1.0)
        _, sent = rig.step(enemy_yaw=0.0, enemy_pitch=5.0)
        self.assertEqual(sent[0].dy, -int(round(look_units(rig.card, 3.5))))
        self.assertEqual(sent[0].dx, 0)

    def test_pitch_scale_and_gain_overrides(self):
        rig = self.rig(pitch_scale=2.0, turn_gain=0.5)
        _, sent = rig.step(enemy_yaw=10.0, enemy_pitch=4.0)
        self.assertEqual(sent[0].dx, look_units(rig.card, 5.0))
        self.assertEqual(sent[0].dy, int(round(look_units(rig.card, 2.0) * 2.0)))

    def test_same_frame_never_yields_two_decisions(self):
        rig = self.rig()
        rig.observe(enemy_yaw=10.0)
        first = rig.tick()
        self.assertEqual(len(first[1]), 1)
        for _ in range(5):
            self.assertEqual(rig.tick(), (R, []))
        rig = self.rig()
        rig.observe()
        self.assertEqual(len(taps(rig.tick()[1])), 1)
        rig.advance(300)                                     # 같은 관측으로 간격이 지나도 또 쏘지 않는다
        self.assertEqual(rig.tick(), (R, []))

    def test_turn_and_fire_never_share_an_observation(self):
        rig = self.rig()
        for n in range(40):
            _, sent = rig.step(enemy_yaw=4.0 if n % 2 else 0.0, enemy_pitch=0.0)
            self.assertLessEqual(len(sent), 1)
            self.assertFalse(taps(sent) and moves(sent))

    def test_big_turn_is_split_by_move_limit(self):
        rig = self.rig(units_per_degree=100)
        _, sent = rig.step(enemy_yaw=40.0, enemy_pitch=0.0)       # 28도 * 100 = 2800 단위 > MAX_MOVE
        self.assertGreater(len(moves(sent)), 1)
        self.assertEqual(sum(m.dx for m in moves(sent)), look_units(rig.card, 40.0 * 0.7))
        for m in moves(sent):
            self.assertLessEqual(abs(m.dx), 2000)

    def test_enemy_seen_must_be_true_and_angles_finite(self):
        for sig in ({'enemy_seen': False}, {'enemy_seen': 1}, {'enemy_seen': MISSING},
                    {'enemy_yaw': float('nan')}, {'enemy_pitch': None}, {'enemy_yaw': True}):
            with self.subTest(sig=sig):
                rig = self.rig()
                status, sent = rig.step(**sig)
                self.assertEqual((status, sent), (R, []))


class SettleTest(unittest.TestCase):
    def rig(self):
        rig = Rig(track_look=True)
        rig.ready()
        return rig

    def test_unsettled_frame_neither_turns_nor_fires(self):
        rig = self.rig()
        _, first = rig.step(dt_ms=100, enemy_yaw=10.0)           # 100 ms에 돌았다
        self.assertEqual(len(moves(first)), 1)
        self.assertEqual(rig.step(dt_ms=50, enemy_yaw=10.0), (R, []))     # 150 ms: 아직 돌기 전 화면일 수 있다
        self.assertEqual(rig.step(dt_ms=50, enemy_yaw=0.0), (R, []))      # 200 ms(= 100 + 설정 100): 아직 안
        status, sent = rig.step(dt_ms=50, enemy_yaw=0.0)                  # 250 ms: 새 화면이다
        self.assertEqual(len(taps(sent)), 1)

    def test_settled_frame_turns_again(self):
        rig = self.rig()
        rig.step(dt_ms=100, enemy_yaw=10.0)
        _, later = rig.step(dt_ms=150, enemy_yaw=10.0)
        self.assertEqual(len(moves(later)), 1)

    def test_unsettled_frame_does_not_refresh_last_seen(self):
        rig = self.rig()
        rig.step(dt_ms=100, enemy_yaw=10.0)
        rig.step(dt_ms=50)
        self.assertEqual(rig.state()['last_seen_ns'], 100 * MS)

    def test_unknown_last_look_is_treated_as_settled(self):
        rig = Rig()                                               # last_look_ns가 없는 actuator
        rig.ready()
        rig.step(dt_ms=100, enemy_yaw=10.0)
        _, again = rig.step(dt_ms=10, enemy_yaw=10.0)
        self.assertEqual(len(moves(again)), 1)
        rig = Rig(track_look=True)                               # 있지만 None
        rig.ready()
        _, sent = rig.step()
        self.assertEqual(len(taps(sent)), 1)


class EndingTest(unittest.TestCase):
    def rig(self, **kw):
        rig = Rig(FakeCard(**kw))
        rig.ready()
        return rig

    def test_budget_ends_and_yield_blocks_condition(self):
        rig = self.rig(engage_ms=300)
        self.assertEqual(rig.step()[0], R)
        self.assertEqual(rig.step()[0], R)
        status, _ = rig.step()                                    # 300 ms
        self.assertEqual(status, S)
        end = rig.kinds('engage_end')
        self.assertEqual(len(end), 1)
        self.assertEqual(end[0][2]['reason'], 'budget')
        self.assertEqual(rig.state()['yield_until_ns'], (300 + 2500) * MS)
        self.assertEqual(rig.state()['reason'], 'budget')
        rig.observe(dt_ms=100)
        self.assertFalse(rig.cond())                              # 양보 중
        rig.observe(dt_ms=2299)                                   # 2699 ms
        self.assertFalse(rig.cond())
        rig.observe(dt_ms=101)                                    # 2800 ms
        self.assertTrue(rig.cond())

    def test_budget_checked_before_judging(self):
        rig = self.rig(engage_ms=300)
        rig.advance(400)
        rig.observe(dt_ms=0)
        status, sent = rig.tick()
        self.assertEqual((status, sent), (S, []))                 # 쏘지 않고 끝난다

    def test_lost_ends_after_lost_ms(self):
        rig = self.rig()
        self.assertEqual(rig.step(enemy_seen=True)[0], R)         # 100 ms에 봤다
        for _ in range(5):                                        # 200..600 ms: 경과 100..500 <= 500
            self.assertEqual(rig.step(enemy_seen=False)[0], R)
        status, sent = rig.step(enemy_seen=False)                 # 700 ms: 600 > 500
        self.assertEqual(status, S)
        self.assertEqual([(i.kind, i.key) for i in sent], [('release', FIRE)])      # 쏜 적이 있으니 뗀다
        end = rig.kinds('engage_end')
        self.assertEqual(end[0][2]['reason'], 'lost')
        self.assertEqual(rig.state()['yield_until_ns'], (700 + 2500) * MS)

    def test_lost_with_no_enemy_from_the_start(self):
        rig = Rig()
        rig.ready(enemy_seen=False)                               # 시작 시각부터 lost_ms를 센다
        for _ in range(5):                                        # 100..500 ms
            self.assertEqual(rig.step(enemy_seen=False)[0], R)
        self.assertEqual(rig.step(enemy_seen=False)[0], S)        # 600 ms

    def test_seen_again_resets_lost_timer(self):
        rig = self.rig()
        for n in range(14):
            status, _ = rig.step(enemy_seen=(n % 4 == 0), enemy_yaw=5.0)    # 400 ms마다 보인다
            self.assertEqual(status, R)

    def test_condition_stays_true_within_lost_ms(self):
        rig = self.rig()
        rig.step(enemy_seen=True)                                 # 100 ms: last_seen 기록
        rig.observe(dt_ms=500, enemy_seen=False)                  # 600 ms
        self.assertTrue(rig.cond())
        rig.observe(dt_ms=1, enemy_seen=False)                    # 601 ms
        self.assertFalse(rig.cond())

    def test_condition_false_without_enemy_and_no_history(self):
        rig = Rig()
        rig.observe(enemy_seen=False)
        self.assertFalse(rig.cond())
        rig.observe(enemy_seen=True)
        self.assertTrue(rig.cond())

    def test_condition_requires_enemy_seen_true(self):
        rig = Rig()
        rig.observe(enemy_seen=1)
        self.assertFalse(rig.cond())
        rig.observe(enemy_seen=MISSING)
        self.assertFalse(rig.cond())

    def test_refused_tap_fails_with_yield(self):
        rig = self.rig()
        rig.refuse.add('tap')
        status, sent = rig.step()
        self.assertEqual(status, F)
        self.assertEqual(rig.kinds('engage_end')[0][2], {'ms': 100, 'shots': 0, 'reason': 'refused'})
        self.assertEqual(rig.state()['reason'], 'refused')
        self.assertEqual(rig.state()['yield_until_ns'], (100 + 2500) * MS)
        self.assertIn(('release', FIRE), [(i.kind, i.key) for i in sent])   # 눌렸을지 모르니 뗀다
        rig.observe()
        self.assertFalse(rig.cond())

    def test_refused_look_fails_with_yield(self):
        rig = self.rig()
        rig.refuse.add('move')
        status, sent = rig.step(enemy_yaw=10.0)
        self.assertEqual(status, F)
        self.assertEqual(rig.kinds('engage_end')[0][2]['reason'], 'refused')
        self.assertEqual(rig.state()['yield_until_ns'], (100 + 2500) * MS)
        self.assertEqual([i for i in sent if i.kind == 'release'], [])   # 쏜 적이 없으면 떼지 않는다

    def test_finished_leaf_sends_nothing_more(self):
        rig = self.rig(engage_ms=100)
        self.assertEqual(rig.step()[0], S)
        for _ in range(3):
            self.assertEqual(rig.step(), (S, []))
        self.assertEqual(len(rig.kinds('engage_end')), 1)

    def test_end_releases_fire_key_only_if_shot(self):
        rig = self.rig(engage_ms=200)
        rig.step(enemy_yaw=10.0)                                  # 돌기만 했다
        status, sent = rig.step(enemy_yaw=10.0)
        self.assertEqual(status, S)
        self.assertEqual([i for i in sent if i.kind == 'release'], [])
        rig = self.rig(engage_ms=200)
        rig.step()                                                # 쐈다
        _, sent = rig.step()
        self.assertEqual([(i.kind, i.key, i.tag) for i in sent if i.kind == 'release'], [('release', FIRE, 'fire')])


class PitchTest(unittest.TestCase):
    def rig(self, **kw):
        rig = Rig(FakeCard(**kw))
        rig.ready()
        return rig

    def test_accumulated_pitch_is_clamped(self):
        rig = self.rig(max_pitch_deg=5)
        _, first = rig.step(enemy_pitch=10.0)                     # 7도를 원하지만 5도까지
        self.assertEqual(moves(first)[0].dy, look_units(rig.card, 5.0))
        self.assertEqual(moves(first)[0].dx, 0)
        for _ in range(5):
            self.assertEqual(rig.step(enemy_pitch=10.0), (R, []))  # 상한이라 더 돌지 않는다
        total = sum(m.dy for m in moves(rig.all_sent))
        self.assertEqual(total, 50)

    def test_negative_clamp_and_return_path(self):
        rig = self.rig(max_pitch_deg=5, turn_gain=0.5)
        rig.step(enemy_pitch=-20.0)                               # -10도를 원하지만 -5도까지
        rig.step(enemy_pitch=-20.0)
        self.assertEqual(sum(m.dy for m in moves(rig.all_sent)), -50)
        # 위쪽 상한에서 아래 적을 보면 되돌아오는 방향으로는 돈다
        _, sent = rig.step(enemy_pitch=4.0)
        self.assertEqual(moves(sent)[0].dy, 20)
        self.assertEqual(sum(m.dy for m in moves(rig.all_sent)), -30)

    def test_halt_undoes_pitch_in_gameplay(self):
        rig = self.rig()
        rig.step(enemy_yaw=10.0, enemy_pitch=5.0)                 # dy +35
        rig.step()                                                # 쐈다
        sent = rig.halt()
        self.assertEqual([(i.kind, i.key) for i in sent[:1]], [('release', FIRE)])
        self.assertEqual([(m.dx, m.dy, m.tag) for m in moves(sent)], [(0, -35, 'look')])

    def test_end_undoes_pitch_in_gameplay(self):
        rig = self.rig(engage_ms=200)
        rig.step(enemy_yaw=10.0, enemy_pitch=5.0)
        _, sent = rig.step()
        self.assertEqual([(m.dx, m.dy) for m in moves(sent)], [(0, -35)])

    def test_undo_follows_pitch_scale(self):
        rig = self.rig(pitch_scale=-1.0)
        rig.step(enemy_pitch=5.0)                                 # dy -35
        self.assertEqual([m.dy for m in moves(rig.halt())], [35])

    def test_halt_outside_gameplay_does_not_undo(self):
        for setup in (lambda r: r.set_class('menu'), lambda r: r.bb.set('forbidden', True),
                      lambda r: r.set_class('forbidden')):
            rig = self.rig()
            rig.step(enemy_yaw=10.0, enemy_pitch=5.0)
            setup(rig)
            self.assertEqual(moves(rig.halt()), [])

    def test_halt_with_observed_non_gameplay_does_not_undo(self):
        rig = self.rig()
        rig.step(enemy_yaw=10.0, enemy_pitch=5.0)
        rig.observe(state='menu')
        self.assertEqual(moves(rig.halt()), [])

    def test_no_undo_when_no_pitch_was_sent(self):
        rig = self.rig()
        rig.step(enemy_yaw=10.0, enemy_pitch=0.0)
        self.assertEqual(moves(rig.halt()), [])

    def test_large_undo_is_chunked(self):
        rig = self.rig(units_per_degree=150, max_pitch_deg=20)
        for _ in range(3):
            rig.step(enemy_pitch=20.0)                            # 14도 -> 2100 단위는 2000으로 자른다
        before = sum(m.dy for m in moves(rig.all_sent))
        self.assertGreater(before, 2000)
        sent = rig.halt()
        self.assertGreater(len(moves(sent)), 1)
        for m in moves(sent):
            self.assertLessEqual(abs(m.dy), 2000)
        self.assertEqual(sum(m.dy for m in moves(sent)), -before)


class PitchRestoreTest(unittest.TestCase):
    """교전이 못 되돌린 세로 회전은 bb pitch_pending_units에 남고, restore_pitch가 나중에 되돌린다."""

    def rig(self, **kw):
        rig = Rig(FakeCard(**kw))
        rig.ready()
        return rig

    def tilted(self, **kw):
        """dy +35만큼 위로 겨눈 교전 하나가 진행 중인 rig."""
        rig = self.rig(**kw)
        rig.step(enemy_yaw=10.0, enemy_pitch=5.0)
        self.assertEqual(sum(m.dy for m in moves(rig.all_sent)), 35)
        return rig

    def big(self):
        """dy 합 2900(2000 + 900)을 쌓은 교전. 되돌리면 MAX_MOVE 조각 둘이 된다."""
        rig = self.rig(units_per_degree=150, max_pitch_deg=20)
        for _ in range(3):
            rig.step(enemy_pitch=20.0)
        self.assertEqual(sum(m.dy for m in moves(rig.all_sent)), 2900)
        return rig

    @staticmethod
    def pending(rig):
        return rig.state()['pitch_pending_units']

    def restore(self, rig):
        rig.sent.clear()
        status = restore_pitch(rig.make_ctx())
        return status, list(rig.sent)

    def make_safe(self, rig):
        rig.set_class('gameplay')
        rig.bb.set('forbidden', False)
        rig.bb.set('frame_age_ms', 0)
        rig.observe()

    def test_registration(self):
        registry = Registry()
        register_combat_leaves(registry)
        self.assertIsNotNone(registry.get_condition('pitch_restore_pending'))
        spec = registry.get_action('restore_pitch')
        self.assertIsNotNone(spec)
        self.assertTrue(spec.instant)
        self.assertIs(spec.impl, restore_pitch)

    def test_end_outside_gameplay_stores_pending_and_sends_no_dy(self):
        def menu(r): r.set_class('menu')
        def forbidden_belief(r): r.set_class('forbidden')
        def forbidden_flag(r): r.bb.set('forbidden', True)
        for i, setup in enumerate((menu, forbidden_belief, forbidden_flag)):
            with self.subTest(case=i):
                rig = self.tilted()
                setup(rig)
                status, sent = rig.step()
                self.assertEqual(status, F)
                self.assertEqual(moves(sent), [])
                self.assertEqual(self.pending(rig), 35)
                self.assertEqual(rig.kinds('engage_end')[0][2]['reason'], 'combat_off')
        rig = self.tilted()                                       # 관측 부류만 gameplay가 아니다
        status, sent = rig.step(state='dialog')
        self.assertEqual(moves(sent), [])
        self.assertEqual(self.pending(rig), 35)

    def test_halt_outside_gameplay_stores_pending(self):
        rig = self.tilted()
        rig.set_class('menu')
        self.assertEqual(moves(rig.halt()), [])
        self.assertEqual(self.pending(rig), 35)

    def test_end_with_stale_or_unknown_frame_stores_pending_and_sends_no_dy(self):
        for age in (201, 5000, None, float('nan'), True):
            with self.subTest(age=age):
                rig = self.tilted()
                rig.bb.set('frame_age_ms', age)
                sent = rig.halt()
                self.assertEqual(moves(sent), [])
                self.assertEqual(self.pending(rig), 35)

    def test_fresh_boundary_is_inclusive(self):
        rig = self.tilted()
        rig.bb.set('frame_age_ms', 200)
        self.assertEqual([m.dy for m in moves(rig.halt())], [-35])
        self.assertEqual(self.pending(rig), 0)

    def test_normal_end_in_gameplay_leaves_pending_zero(self):
        rig = self.rig(engage_ms=200)
        rig.step(enemy_yaw=10.0, enemy_pitch=5.0)
        _, sent = rig.step()
        self.assertEqual([m.dy for m in moves(sent)], [-35])
        self.assertEqual(self.pending(rig), 0)
        rig = self.tilted()
        rig.halt()
        self.assertEqual(self.pending(rig), 0)
        rig = self.rig()                                           # 세로를 안 돌렸다
        rig.step(enemy_yaw=10.0)
        rig.halt()
        self.assertEqual(self.pending(rig), 0)

    def test_pending_is_true_later_in_gameplay_with_fresh_frame_and_restore_sends_opposite(self):
        rig = self.tilted()
        rig.set_class('menu')
        rig.step()
        self.assertEqual(self.pending(rig), 35)
        self.make_safe(rig)
        self.assertTrue(pitch_restore_pending(rig.make_ctx()))
        status, sent = self.restore(rig)
        self.assertEqual(status, S)
        self.assertEqual([(i.kind, i.dx, i.dy, i.tag) for i in sent], [('move', 0, -35, 'look')])
        self.assertEqual(self.pending(rig), 0)
        self.assertFalse(pitch_restore_pending(rig.make_ctx()))
        self.assertEqual(self.restore(rig), (F, []))               # 두 번 되돌리지 않는다

    def test_restore_keeps_other_blackboard_fields(self):
        rig = self.tilted()
        rig.set_class('menu')
        rig.step()
        before = dict(rig.state())
        self.make_safe(rig)
        self.restore(rig)
        after = dict(rig.state())
        self.assertEqual(after.pop('pitch_pending_units'), 0)
        before.pop('pitch_pending_units')
        self.assertEqual(after, before)

    def test_restore_total_is_exact_and_chunked_for_large_pending(self):
        rig = self.big()
        rig.bb.set('frame_age_ms', 900)
        rig.halt()
        self.assertEqual(self.pending(rig), 2900)
        self.make_safe(rig)
        status, sent = self.restore(rig)
        self.assertEqual(status, S)
        self.assertEqual([m.dy for m in moves(sent)], [-2000, -900])
        self.assertEqual(self.pending(rig), 0)

    def test_negative_pending_restores_upwards_in_reverse(self):
        rig = self.rig(pitch_scale=-1.0)
        rig.step(enemy_pitch=5.0)                                  # dy -35
        rig.set_class('menu')
        rig.halt()
        self.assertEqual(self.pending(rig), -35)
        self.make_safe(rig)
        self.assertEqual([m.dy for m in moves(self.restore(rig)[1])], [35])

    def test_not_restored_while_forbidden_nongameplay_or_stale(self):
        def forbidden_flag(r): r.bb.set('forbidden', True)
        def belief_menu(r): r.set_class('menu')
        def belief_forbidden(r): r.set_class('forbidden')
        def obs_dialog(r): r.observe(state='dialog')
        def stale(r): r.bb.set('frame_age_ms', 250)
        def unknown_age(r): r.bb.set('frame_age_ms', None)
        for i, setup in enumerate((forbidden_flag, belief_menu, belief_forbidden, obs_dialog, stale, unknown_age)):
            with self.subTest(case=i):
                rig = self.tilted()
                rig.set_class('menu')
                rig.step()
                self.make_safe(rig)
                setup(rig)
                self.assertFalse(pitch_restore_pending(rig.make_ctx()))
                self.assertEqual(self.restore(rig), (F, []))
                self.assertEqual(self.pending(rig), 35)

    def test_condition_needs_config_and_nonzero_pending(self):
        rig = self.tilted()
        rig.halt()                                                 # 되돌렸으니 0
        self.assertFalse(pitch_restore_pending(rig.make_ctx()))
        rig = self.tilted()
        rig.set_class('menu')
        rig.step()
        self.make_safe(rig)
        self.assertTrue(pitch_restore_pending(rig.make_ctx()))
        for card in (FakeCard(mission=False), FakeCard(enemy_marker=False), FakeCard(combat_hud=False),
                     FakeCard(fire_key='w')):
            rig.card = card
            self.assertFalse(pitch_restore_pending(rig.make_ctx()))
            self.assertEqual(self.restore(rig), (F, []))
        self.assertFalse(pitch_restore_pending(TickContext(bb=Blackboard(), snap={}, now_ns=0, actuator=rig,
                                                           emit=lambda *a: None, services={})))

    def test_refused_first_chunk_keeps_everything_pending_and_retry_works(self):
        rig = self.big()
        rig.bb.set('frame_age_ms', 900)
        rig.halt()
        self.make_safe(rig)
        rig.refuse.add('move')
        status, sent = self.restore(rig)
        self.assertEqual(status, F)
        self.assertEqual(self.pending(rig), 2900)
        rig.refuse.clear()
        status, sent = self.restore(rig)
        self.assertEqual(status, S)
        self.assertEqual(sum(m.dy for m in moves(sent)), -2900)
        self.assertEqual(self.pending(rig), 0)

    def test_refused_second_chunk_keeps_the_remainder(self):
        rig = self.big()
        rig.bb.set('frame_age_ms', 900)
        rig.halt()
        self.make_safe(rig)
        rig.fail_move_at = 2
        status, sent = self.restore(rig)
        self.assertEqual(status, F)
        self.assertEqual(self.pending(rig), 900)                   # 첫 조각(-2000)은 나갔고 나머지가 남는다
        rig.fail_move_at = None
        status, sent = self.restore(rig)
        self.assertEqual((status, [m.dy for m in moves(sent)]), (S, [-900]))
        self.assertEqual(self.pending(rig), 0)

    def test_in_leaf_undo_refusal_keeps_the_remainder_pending(self):
        rig = self.big()
        rig.fail_move_at = 2
        rig.moves_seen = 0
        sent = rig.halt()
        self.assertEqual([m.dy for m in moves(sent)], [-2000, -900])  # 둘째는 거절됐다
        self.assertEqual(self.pending(rig), 900)

    def test_restore_never_sends_fire_or_release(self):
        rig = self.big()
        rig.step()                                                 # 쐈다
        rig.bb.set('frame_age_ms', 900)
        rig.halt()
        self.make_safe(rig)
        _, sent = self.restore(rig)
        self.assertTrue(sent)
        self.assertEqual(fire_intents(sent), [])
        for i in sent:
            self.assertEqual((i.kind, i.tag, i.dx), ('move', 'look', 0))
        self.assertEqual([i for i in sent if i.key], [])

    def test_new_engagement_folds_pending_and_its_final_undo_restores_the_sum(self):
        rig = self.tilted()
        rig.set_class('menu')
        rig.step()
        self.assertEqual(self.pending(rig), 35)
        self.make_safe(rig)
        rig.leaf = EngageEnemy()
        rig.begin()
        self.assertEqual(self.pending(rig), 0)                     # 이어받았으니 지운다
        self.assertFalse(pitch_restore_pending(rig.make_ctx()))
        _, sent = rig.step(enemy_pitch=5.0)                        # 이어받은 3.5도 위에 3.5도를 더 돈다
        self.assertEqual([m.dy for m in moves(sent)], [35])
        sent = rig.halt()
        self.assertEqual([m.dy for m in moves(sent)], [-70])       # 앞 교전 몫까지 한 번에 되돌린다
        self.assertEqual(self.pending(rig), 0)
        self.assertFalse(pitch_restore_pending(rig.make_ctx()))

    def test_new_engagement_without_further_turn_restores_carried_pitch(self):
        rig = self.tilted()
        rig.set_class('menu')
        rig.step()
        self.make_safe(rig)
        rig.leaf = EngageEnemy()
        rig.begin()
        self.assertEqual([m.dy for m in moves(rig.halt())], [-35])
        self.assertEqual(self.pending(rig), 0)

    def test_new_engagement_ending_unsafely_again_keeps_the_whole_sum_pending(self):
        rig = self.tilted()
        rig.set_class('menu')
        rig.step()
        self.make_safe(rig)
        rig.leaf = EngageEnemy()
        rig.begin()
        rig.step(enemy_pitch=5.0)
        rig.bb.set('frame_age_ms', 900)
        self.assertEqual(moves(rig.halt()), [])
        self.assertEqual(self.pending(rig), 70)
        self.make_safe(rig)
        self.assertEqual([m.dy for m in moves(self.restore(rig)[1])], [-70])

    def test_pending_survives_publishing_of_a_later_engagement_start_without_card_pitch(self):
        rig = self.tilted()
        rig.set_class('menu')
        rig.step()
        rig.advance(10)
        self.assertEqual(self.pending(rig), 35)                    # 시간이 가도, 조건을 불러도 그대로다
        rig.cond()
        self.assertEqual(self.pending(rig), 35)

    def test_pitch_clamp_counts_the_carried_tilt(self):
        rig = self.tilted(max_pitch_deg=5)                         # 3.5도까지 돌았다
        rig.set_class('menu')
        rig.step()
        self.make_safe(rig)
        rig.leaf = EngageEnemy()
        rig.begin()
        _, sent = rig.step(enemy_pitch=10.0)                       # 상한 5도까지만: 1.5도 = 15단위
        self.assertEqual([m.dy for m in moves(sent)], [15])


class HaltTest(unittest.TestCase):
    def rig(self, **kw):
        rig = Rig(FakeCard(**kw))
        rig.ready()
        return rig

    def test_halt_releases_sets_yield_and_emits(self):
        rig = self.rig()
        rig.step()                                                # 100 ms: 쐈다
        rig.advance(50)
        sent = rig.halt()
        self.assertEqual([(i.kind, i.key, i.tag) for i in sent], [('release', FIRE, 'fire')])
        self.assertEqual(rig.state()['yield_until_ns'], (150 + 2500) * MS)
        self.assertEqual(rig.state()['reason'], 'halted')
        end = rig.kinds('engage_end')
        self.assertEqual(len(end), 1)
        self.assertEqual(end[0][2], {'ms': 150, 'shots': 1, 'reason': 'halted', 'by': 'preempted'})   # 가드는 열려 있었다
        rig.observe()
        self.assertFalse(rig.cond())                              # halt도 양보를 둔다

    def test_halt_without_shot_sends_no_release(self):
        rig = self.rig()
        rig.step(enemy_yaw=0.0, enemy_seen=False)
        self.assertEqual(rig.halt(), [])
        self.assertEqual(rig.kinds('engage_end')[0][2]['reason'], 'halted')
        self.assertEqual(rig.kinds('engage_end')[0][2]['shots'], 0)

    def test_halt_twice_emits_once(self):
        rig = self.rig()
        rig.step()
        rig.halt()
        self.assertEqual(rig.halt(), [])
        self.assertEqual(len(rig.kinds('engage_end')), 1)

    def test_halt_after_natural_end_emits_nothing_more(self):
        rig = self.rig(engage_ms=100)
        rig.step()
        before = len(rig.events)
        self.assertEqual(rig.halt(), [])
        self.assertEqual(len(rig.events), before)

    def test_halt_never_started_does_nothing(self):
        rig = Rig(FakeCard(mission=False))
        rig.begin()
        self.assertEqual(rig.halt(), [])
        self.assertEqual(rig.events, [])
        self.assertIsNone(rig.state())

    def test_tick_after_halt_sends_nothing(self):
        rig = self.rig()
        rig.step()
        rig.halt()
        rig.observe()
        self.assertEqual(rig.tick()[1], [])


class EventAndBlackboardTest(unittest.TestCase):
    def test_start_event_payload(self):
        rig = Rig()
        rig.observe(enemy_yaw=3.5, enemy_pitch=-1.25, enemy_count=3)
        rig.begin()
        self.assertEqual(rig.events, [('bt', 'engage_start', {'yaw': 3.5, 'pitch': -1.25, 'count': 3})])
        for v in rig.events[0][2].values():
            self.assertNotIsInstance(v, bool)

    def test_start_event_defaults_when_signals_absent(self):
        rig = Rig()
        rig.observe(enemy_yaw=MISSING, enemy_pitch=MISSING, enemy_count=MISSING)
        rig.begin()
        self.assertEqual(rig.events[0][2], {'yaw': 0.0, 'pitch': 0.0, 'count': 0})

    def test_end_event_payload_keys(self):
        rig = Rig(FakeCard(engage_ms=300))
        rig.ready()
        rig.step()
        rig.step()
        rig.step()
        (src, kind, data), = rig.kinds('engage_end')
        self.assertEqual((src, kind), ('bt', 'engage_end'))
        self.assertEqual(set(data), {'ms', 'shots', 'reason'})
        self.assertEqual(data, {'ms': 300, 'shots': 1, 'reason': 'budget'})
        self.assertIsInstance(data['ms'], int)

    def test_blackboard_layout(self):
        rig = Rig()
        rig.observe()
        self.assertIsNone(rig.state())                            # 시작 전에는 쓰지 않는다
        rig.cond()
        self.assertIsNone(rig.state())                            # 조건은 쓰지 않는다
        rig.begin()
        me = id(rig.leaf)                                         # 넘겨받기 판단용 주인(12-05 U3)
        self.assertEqual(rig.state(), {'last_seen_ns': 0 + 100 * MS, 'yield_until_ns': None, 'shots': 0, 'reason': '',
                                       'owner': me, 'pitch_pending_units': 0})
        rig.step()
        self.assertEqual(rig.state(), {'last_seen_ns': 200 * MS, 'yield_until_ns': None, 'shots': 1, 'reason': '',
                                       'owner': me, 'pitch_pending_units': 0})
        self.assertEqual(set(rig.state()), {'last_seen_ns', 'yield_until_ns', 'shots', 'reason', 'owner', 'pitch_pending_units'})

    def test_new_engagement_keeps_yield_until_prior_value_valid(self):
        rig = Rig(FakeCard(engage_ms=100))
        rig.ready()
        rig.step()
        until = rig.state()['yield_until_ns']
        rig.observe(dt_ms=3000)
        self.assertTrue(rig.cond())
        rig.leaf = EngageEnemy()
        rig.begin()
        self.assertEqual(rig.state()['yield_until_ns'], until)


class CoverTurnTest(unittest.TestCase):
    """12-05 Head U2: 갈매기표 없는 마름모(enemy_cover, 엄폐물 뒤 적)는 돌기에만 쓰고 절대 발사 근거가 되지 않는다."""

    def cover_rig(self, **sig):
        rig = Rig()
        rig.observe(**{'enemy_seen': False, 'enemy_cover': True, 'enemy_cover_yaw': 20.0, **sig})
        return rig

    def test_turns_toward_the_cover_marker_once_per_observation(self):
        rig = self.cover_rig()
        self.assertTrue(cover_turn_ready(rig.make_ctx()))
        self.assertIs(turn_to_cover(rig.make_ctx()), S)
        self.assertEqual([(i.kind, i.dx, i.dy, i.tag) for i in rig.sent], [('move', 140, 0, 'look')])   # 20도 x 0.7 x 10
        self.assertEqual([d for s, k, d in rig.events if k == 'cover_turn'], [{'yaw': 20.0}])
        self.assertFalse(cover_turn_ready(rig.make_ctx()))                       # 같은 관측에서 두 번 돌지 않는다
        self.assertIs(turn_to_cover(rig.make_ctx()), F)
        rig.observe(enemy_seen=False, enemy_cover=True, enemy_cover_yaw=-12.0)
        self.assertIs(turn_to_cover(rig.make_ctx()), S)
        self.assertEqual(rig.sent[-1].dx, look_units(rig.card, -12.0 * 0.7))

    def test_cover_alone_never_fires(self):
        rig = self.cover_rig()
        for k in range(40):
            rig.observe(enemy_seen=False, enemy_cover=True, enemy_cover_yaw=(0.0, 3.0, 25.0, -30.0)[k % 4])
            ctx = rig.make_ctx()
            self.assertFalse(enemy_engageable(ctx))
            turn_to_cover(ctx)
        self.assertTrue(rig.sent)
        self.assertEqual([i for i in rig.sent if i.kind != 'move'], [])
        self.assertEqual([i for i in rig.sent if i.key == FIRE], [])
        rig.leaf.start(rig.make_ctx())                                           # 교전 잎을 억지로 돌려도 쏘지 않는다
        for _ in range(10):
            status, sent = rig.step(enemy_seen=False, enemy_cover=True, enemy_cover_yaw=0.0)
            self.assertEqual([i for i in sent if i.kind == 'tap'], [])

    def test_not_ready_cases(self):
        cases = {'skull seen (engage first)': {'enemy_seen': True}, 'combat off': {'combat': False},
                 'combat not True itself': {'combat': 1}, 'no cover': {'enemy_cover': False},
                 'cover missing': {'enemy_cover': MISSING}, 'inside align': {'enemy_cover_yaw': 5.0},
                 'yaw not finite': {'enemy_cover_yaw': float('nan')}}
        for name, sig in cases.items():
            with self.subTest(name):
                rig = self.cover_rig(**sig)
                self.assertFalse(cover_turn_ready(rig.make_ctx()))
                self.assertIs(turn_to_cover(rig.make_ctx()), F)
                self.assertEqual(rig.sent, [])
        for name, setup in (('menu', lambda r: r.set_class('menu')), ('blind', lambda r: r.bb.set('frame_age_ms', 500)),
                            ('no combat section', None)):
            with self.subTest(name):
                rig = Rig(FakeCard(mission=False)) if setup is None else self.cover_rig()
                if setup is None:
                    rig.observe(enemy_seen=False, enemy_cover=True, enemy_cover_yaw=20.0)
                else:
                    setup(rig)
                self.assertFalse(cover_turn_ready(rig.make_ctx()))

    def test_unsettled_frame_does_not_turn(self):
        rig = Rig(track_look=True)
        rig.observe(enemy_seen=False, enemy_cover=True, enemy_cover_yaw=20.0)
        rig.last_look_ns = int(rig.t_ms * MS)                                    # 이 관측과 같은 때 돌았다
        self.assertFalse(cover_turn_ready(rig.make_ctx()))


def dead_by_hp(rig, dead=True):
    """MissionMonitor가 쓰는 bb.hp_dead(떨어진 뒤 1초 넘게 이어진 0 읽기, 규칙은 test_mission_monitor)를 흉내 낸다."""
    rig.bb.set('hp_dead', dead)


class DeathScreenTest(unittest.TestCase):
    """38차 20261205-163408 145.2~145.8초: HP 0 확정 뒤 죽는 화면의 빨간 글리치를 해골로 읽고 2발 쐈다. 12-05 Head: 죽음 가드는
    카드 상태 dying·death(게임 화면 아님)가 1차, 2차는 확정 체력 0 이하(hp_number 180b741 뒤 살아서 확정 0 없음)와 확정이 끊긴 때의
    bb.hp_dead(떨어진 뒤 1초 넘게 이어진 0 읽기)."""

    def test_dying_state_is_never_engageable(self):
        rig = Rig()
        rig.observe(state='dying', enemy_seen=True, hp=150)
        self.assertFalse(enemy_engageable(rig.make_ctx()))

    def test_dead_by_hp_is_never_engageable_and_never_turns_to_cover(self):
        rig = Rig()
        rig.observe(enemy_seen=True, hp=0)
        dead_by_hp(rig)
        self.assertFalse(enemy_engageable(rig.make_ctx()))
        rig.observe(enemy_seen=False, enemy_cover=True, enemy_cover_yaw=20.0, hp=0)
        self.assertFalse(cover_turn_ready(rig.make_ctx()))

    def test_confirmed_hp_zero_blocks(self):
        # 12-05 Head: hp_number 180b741 뒤 살아서 확정 0은 없다(32~39차 확정 0 구간 51개 모두 사망 앞) -> hp == 0이면 닫는다
        for hp in (0, -5, 0.0):
            rig = Rig()
            rig.observe(enemy_seen=True, hp=hp)
            self.assertFalse(enemy_engageable(rig.make_ctx()), hp)
        for name, dead in (('flag False', False), ('flag not True itself', 1)):
            with self.subTest(name):
                rig = Rig()
                rig.observe(enemy_seen=True, hp=150)
                dead_by_hp(rig, dead)
                self.assertTrue(enemy_engageable(rig.make_ctx()))
        for hp in (1, 200, MISSING, None):
            rig = Rig()
            rig.observe(enemy_seen=True, hp=hp)
            self.assertTrue(enemy_engageable(rig.make_ctx()), hp)


CHEV = {'enemy_seen': False, 'enemy_count': 0, 'hp': 150, 'enemy_chevron': True, 'enemy_chevron_x': 0.52,
        'enemy_chevron_y': 0.4, 'enemy_chevron_w': 8, 'enemy_chevron_h': 5, 'enemy_chevron_ring': 0.05,
        'enemy_chevron_yaw': 0.0, 'enemy_chevron_pitch': 0.0}


class ChevronEngageTest(unittest.TestCase):
    """12-05 Head U3: 39차 적은 해골 없이 머리 위 갈매기표만 보였다. 고립 갈매기표는 전투 신호·게임 화면·체력 > 0·해골 없음·
    최근 3초 안 피격·같은 자리 연속 2관측·조준선 2도 안이 모두 참일 때만 쏜다(fire_chevron)."""

    def rig(self):
        rig = Rig()
        rig.leaf = EngageChevron()
        return rig

    def see(self, rig, n=2, hit_age_ms=500, dt_ms=100, **sig):
        """갈매기표 관측 하나를 올리고 MissionMonitor가 쓰는 bb.chevron_track(n)·hit_ns를 흉내 낸다(hit_age_ms None이면 피격 없음)."""
        rig.observe(dt_ms, **{**CHEV, **sig})
        rig.bb.set('chevron_track', {'frame_id': rig.frame, 'n': n, 'x': 0.52, 'y': 0.4})
        rig.bb.set('hit_ns', None if hit_age_ms is None else int((rig.t_ms - hit_age_ms) * MS))

    def test_fires_only_with_every_gate_and_reports_fire_chevron(self):
        rig = self.rig()
        self.see(rig, dt_ms=0)
        self.assertTrue(chevron_engageable(rig.make_ctx()))
        self.assertFalse(enemy_engageable(rig.make_ctx()))                     # 해골 교전은 그대로 갈매기표를 쓰지 않는다
        rig.begin()
        status, sent = rig.tick()
        self.assertEqual([(i.kind, i.key, i.tag) for i in sent], [('tap', FIRE, 'fire')])
        fired = [d for s, k, d in rig.events if k == 'fire_chevron']
        self.assertEqual(fired, [{'x': 0.52, 'y': 0.4, 'w': 8, 'h': 5, 'ring': 0.05, 'yaw': 0.0, 'pitch': 0.0,
                          'reticle': 'none'}])
        self.assertEqual(len(rig.kinds('engage_start')), 1)
        state = rig.state()
        self.assertEqual(state['chevron_seen_ns'], 0)
        self.assertIsNone(state.get('last_seen_ns'))                             # 해골을 본 시각으로 치지 않는다

    def test_off_aim_turns_without_firing(self):
        rig = self.rig()
        self.see(rig, dt_ms=0, enemy_chevron_yaw=10.0, enemy_chevron_pitch=0.0)
        rig.begin()
        status, sent = rig.tick()
        self.assertEqual([i.kind for i in sent], ['move'])
        self.assertEqual(rig.kinds('fire_chevron'), [])

    ZERO = {'no recent hit': {'hit_age_ms': None}, 'hit 3.1 s ago': {'hit_age_ms': CHEVRON_HIT_MS + 100},
            'hit in the future': {'hit_age_ms': -100},
            'combat off': {'combat': False}, 'combat missing': {'combat': MISSING}, 'combat not True itself': {'combat': 1},
            'dying state': {'state': 'dying'}, 'hp 0': {'hp': 0}, 'hp negative': {'hp': -5},
            'hp missing': {'hp': MISSING}, 'hp None': {'hp': None},
            'hp nan': {'hp': float('nan')}, 'one observation only': {'n': 1}, 'skull visible': {'enemy_seen': True},
            'not isolated (perception rejected)': {'enemy_chevron': False}, 'chevron missing': {'enemy_chevron': MISSING},
            'chevron not True itself': {'enemy_chevron': 1}, 'yaw nan': {'enemy_chevron_yaw': float('nan')},
            'observed state not gameplay': {'state': 'menu'}}

    def test_zero_fire_cases(self):
        for name, over in self.ZERO.items():
            with self.subTest(name):
                rig = self.rig()
                self.see(rig, dt_ms=0, **over)
                self.assertFalse(chevron_engageable(rig.make_ctx()))
                rig.begin()                                                       # 가드를 건너뛰고 잎을 억지로 돌려도 쏘지 않는다
                for _ in range(20):
                    self.see(rig, **over)
                    status, sent = rig.tick()
                    self.assertEqual([i for i in sent if i.kind == 'tap'], [])
                self.assertEqual(rig.kinds('fire_chevron'), [])
        for name, setup in (('belief menu', lambda r: r.set_class('menu')), ('forbidden', lambda r: r.bb.set('forbidden', True))):
            with self.subTest(name):
                rig = self.rig()
                self.see(rig, dt_ms=0)
                setup(rig)
                self.assertFalse(chevron_engageable(rig.make_ctx()))
        rig = Rig(FakeCard(mission=False))
        rig.leaf = EngageChevron()
        self.see(rig, dt_ms=0)
        self.assertFalse(chevron_engageable(rig.make_ctx()))                     # mission.combat 절이 없으면 꺼짐

    def test_dead_by_hp_never_fires(self):
        rig = self.rig()
        self.see(rig, dt_ms=0, hp=0)
        dead_by_hp(rig)
        self.assertFalse(chevron_engageable(rig.make_ctx()))
        rig.begin()                                                               # 가드를 건너뛰어도 잎이 다시 본다
        for _ in range(10):
            self.see(rig, hp=0)
            status, sent = rig.tick()
            self.assertEqual([i for i in sent if i.kind == 'tap'], [])
        rig = self.rig()
        self.see(rig, dt_ms=0, hp=150)                                           # 확정 hp가 양수여도 bb.hp_dead 깃발만으로 닫힌다
        self.assertTrue(chevron_engageable(rig.make_ctx()))
        dead_by_hp(rig)
        self.assertFalse(chevron_engageable(rig.make_ctx()))

    def test_real_detector_output_for_non_isolated_chevrons_never_fires(self):
        # 해골 아래 갈매기표·빨간 물체 옆 갈매기표: 카드 enemy_marker로 실제 make_signals를 돌린 신호를 그대로 먹인다
        from pathlib import Path
        from agent.perception.enemy_marker import make_signals
        from agent.tests.test_enemy_marker import RED, blank, diamond_patch, paste, thick_chevron_patch
        from agent.world.gamecard import GameCard
        spec = GameCard.load(Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json').enemy_marker()
        signals = make_signals(spec)
        lone = paste(blank(), thick_chevron_patch(), 660, 300)
        under_skull = paste(paste(blank(), diamond_patch(), 660, 278), thick_chevron_patch(), 660, 300)
        by_red = paste(blank(), thick_chevron_patch(), 660, 300)
        by_red[280:296, 640:700] = RED
        by_red[280:320, 665:700] = RED
        for name, img, fires in (('isolated', lone, True), ('under a skull', under_skull, False), ('next to red', by_red, False)):
            with self.subTest(name):
                rig = self.rig()
                det = {k: v for k, v in signals(img).items() if k.startswith('enemy_')}
                det['enemy_chevron_yaw'], det['enemy_chevron_pitch'] = 0.0, 0.0      # 조준선 위로 옮겨 놓은 셈
                self.see(rig, dt_ms=0, **det)
                self.assertIs(chevron_engageable(rig.make_ctx()), fires)
                rig.begin()
                status, sent = rig.tick()
                self.assertEqual(any(i.kind == 'tap' for i in sent), fires)

    def test_track_of_another_frame_is_not_a_streak(self):
        rig = self.rig()
        self.see(rig, dt_ms=0)
        rig.bb.set('chevron_track', {'frame_id': rig.frame - 1, 'n': 5, 'x': 0.52, 'y': 0.4})
        self.assertFalse(chevron_engageable(rig.make_ctx()))

    def test_yield_and_lost_ms(self):
        rig = self.rig()
        self.see(rig, dt_ms=0)
        rig.bb.set('combat_engage', {'yield_until_ns': 200 * MS})
        self.assertFalse(chevron_engageable(rig.make_ctx()))
        rig.bb.set('combat_engage', {'chevron_seen_ns': 0})
        self.see(rig, dt_ms=300, enemy_chevron=False)                             # 잠깐 놓쳐도 lost_ms(500) 안이면 이어 간다
        self.assertTrue(chevron_engageable(rig.make_ctx()))
        self.see(rig, dt_ms=300, enemy_chevron=False)
        self.assertFalse(chevron_engageable(rig.make_ctx()))

    def test_skull_engagement_keeps_chevron_seen(self):
        rig = Rig()
        rig.bb.set('combat_engage', {'chevron_seen_ns': 7})
        rig.ready()
        rig.tick()
        self.assertEqual(rig.state()['chevron_seen_ns'], 7)
        self.assertIsNotNone(rig.state()['last_seen_ns'])


class CyanGateTest(unittest.TestCase):
    """12-05 Head U5: 40~42차 갈매기표 발사 303발 중 222발이 조준선 청록(밴 문·방벽·차체)이었다. 조준선이 청록이면 겨눈 표적에 쏘지 않고
    교전을 끝낸다. 48차 20261205-204831 230~237초: 밴 차체의 불꽃이 명중 X로 오인되어 bb.aim_good_ns가 갱신돼도(조준선은 청록) 유예 없이
    쏘지 않는다(청록 확정이면 어떤 발사 잎도 쏘지 않는다). 'unknown'은 지금처럼 쏜다."""

    def chev(self):
        rig = Rig()
        rig.leaf = EngageChevron()
        return rig

    def see(self, rig, dt_ms=100, good_age_ms=None, **sig):
        rig.observe(dt_ms, **{**CHEV, **sig})
        rig.bb.set('chevron_track', {'frame_id': rig.frame, 'n': 2, 'x': 0.52, 'y': 0.4})
        rig.bb.set('hit_ns', int((rig.t_ms - 500) * MS))
        rig.bb.set('aim_good_ns', None if good_age_ms is None else int((rig.t_ms - good_age_ms) * MS))

    def test_cyan_on_target_closes_both_gates(self):
        rig = self.chev()
        self.see(rig, dt_ms=0, reticle_state='cyan')
        self.assertFalse(chevron_engageable(rig.make_ctx()))
        skull = Rig()
        skull.observe(0, reticle_state='cyan')
        self.assertFalse(enemy_engageable(skull.make_ctx()))
        for xh in ('red', 'unknown', MISSING):                                     # 빨강·모름·신호 없음은 지금처럼 쏜다
            with self.subTest(xh):
                rig = self.chev()
                self.see(rig, dt_ms=0, reticle_state=xh)
                self.assertTrue(chevron_engageable(rig.make_ctx()))
                skull = Rig()
                skull.observe(0, reticle_state=xh)
                self.assertTrue(skull.cond())

    def test_no_grace_after_red_or_hit_on_cyan(self):
        # 41차 178.3·179.4초 HEADSHOT은 176.05초 빨강 뒤 조준선 청록인 채 맞았지만, 48차 233.63·234.17초는 밴 차체 불꽃의
        # 명중 X 오인이 유예를 236초대까지 늘려 청록에서 16발을 쐈다. 그래서 빨강·명중 직후여도 청록이면 닫힌다
        for age in (0, 1000, CYAN_GRACE_MS - 1, CYAN_GRACE_MS + 1, -10):
            with self.subTest(age=age):
                rig = self.chev()
                self.see(rig, dt_ms=0, reticle_state='cyan', good_age_ms=age)
                self.assertFalse(chevron_engageable(rig.make_ctx()))
                skull = Rig()
                skull.observe(0, reticle_state='cyan')
                skull.bb.set('aim_good_ns', int((skull.t_ms - age) * MS))
                self.assertFalse(enemy_engageable(skull.make_ctx()))
        rig = Rig(FakeCard(cyan_grace_ms=5000))                                    # 카드 유예를 늘려도 마찬가지
        rig.leaf = EngageChevron()
        self.see(rig, dt_ms=0, reticle_state='cyan', good_age_ms=4000)
        self.assertFalse(chevron_engageable(rig.make_ctx()))

    def test_cyan_fires_nothing_even_right_after_red_or_a_hit_marker(self):
        # 48차: aim_good_ns가 방금(0 ms, 1000 ms 전) 있고 명중 X(hit_confirm)가 보여도 어떤 발사 잎도 청록에서 탭하지 않는다
        for age in (0, 1000):
            with self.subTest(leaf='EngageEnemy', age=age):
                rig = Rig()
                rig.observe(0, reticle_state='cyan', hit_confirm=True)
                rig.bb.set('aim_good_ns', int((rig.t_ms - age) * MS))
                rig.begin()
                status, sent = rig.tick()
                self.assertEqual(taps(sent), [])
                self.assertEqual(status, S)
                self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'cyan')
                self.assertEqual(rig.kinds('engage_end')[-1][2]['shots'], 0)
            with self.subTest(leaf='EngageChevron', age=age):
                rig = self.chev()
                self.see(rig, dt_ms=0, reticle_state='cyan', hit_confirm=True, good_age_ms=age)
                rig.begin()
                status, sent = rig.tick()
                self.assertEqual(taps(sent), [])
                self.assertEqual(status, S)
                self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'cyan')
                self.assertEqual(rig.kinds('fire_chevron'), [])
            with self.subTest(leaf='fire_reticle_red', age=age):
                rig = Rig(FakeCard(reticle_red={'streak': 2}))
                rig.observe(0, enemy_seen=False, reticle_state='cyan', hit_confirm=True)
                rig.bb.set('reticle_red_streak', {'n': 2, 'frame_id': rig.frame, 't_ns': int(rig.t_ms * MS)})
                rig.bb.set('aim_good_ns', int((rig.t_ms - age) * MS))
                self.assertFalse(reticle_red_ready(rig.make_ctx()))
                self.assertIs(fire_reticle_red(rig.make_ctx()), F)
                self.assertEqual(taps(rig.all_sent), [])
        for age in (0, 1000):                                                      # 'unknown'은 그대로 문을 지난다
            with self.subTest(leaf='EngageEnemy unknown', age=age):
                rig = Rig()
                rig.observe(0, reticle_state='unknown', hit_confirm=True)
                rig.bb.set('aim_good_ns', int((rig.t_ms - age) * MS))
                rig.begin()
                status, sent = rig.tick()
                self.assertEqual(len(taps(sent)), 1)
                self.assertEqual(status, R)
            with self.subTest(leaf='EngageChevron unknown', age=age):
                rig = self.chev()
                self.see(rig, dt_ms=0, reticle_state='unknown', hit_confirm=True, good_age_ms=age)
                rig.begin()
                status, sent = rig.tick()
                self.assertEqual(len(taps(sent)), 1)
                self.assertEqual(status, R)

    def test_off_target_cyan_still_turns_toward_the_marker(self):
        rig = self.chev()
        self.see(rig, dt_ms=0, reticle_state='cyan', enemy_chevron_yaw=10.0)
        self.assertTrue(chevron_engageable(rig.make_ctx()))                       # 조준선 밖 표적: 돌아 겨눈다
        rig.begin()
        status, sent = rig.tick()
        self.assertEqual([i.kind for i in sent], ['move'])
        self.see(rig, reticle_state='cyan', enemy_chevron_yaw=0.0)                     # 겨눴더니 엄폐물: 쏘지 않고 끝
        status, sent = rig.tick()
        self.assertEqual(status, S)
        self.assertEqual(taps(sent), [])
        self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'cyan')
        self.assertEqual(rig.kinds('fire_chevron'), [])

    def test_engagement_turning_cyan_stops_without_firing(self):
        for leaf, sig in ((EngageChevron, {}), (EngageEnemy, {'enemy_seen': True, 'enemy_yaw': 0.0, 'enemy_pitch': 0.0})):
            with self.subTest(leaf.__name__):
                rig = Rig()
                rig.leaf = leaf()
                self.see(rig, dt_ms=0, **sig)
                rig.begin()
                status, sent = rig.tick()
                self.assertEqual(len(taps(sent)), 1)
                self.assertIsNotNone(rig.bb.get('combat_fire_ns'))                # 쏜 시각은 자리 옮기기의 진척
                fired_ns = rig.bb.get('combat_fire_ns')
                for _ in range(3):
                    self.see(rig, reticle_state='cyan', **sig)
                    status, sent = rig.tick()
                    if status != R:
                        break
                self.assertEqual(status, S)
                self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'cyan')
                self.assertEqual(rig.bb.get('combat_fire_ns'), fired_ns)
                self.assertEqual(len([i for i in rig.all_sent if i.kind == 'tap']), 1)

    def test_off_target_cyan_waits_after_a_cyan_end(self):
        # 리뷰 P1: 세로로 어긋난 해골(pitch 8 > align 5)은 돌아 겨누고 cyan으로 끝나며 세로 회전을 되돌려 다시 어긋난다.
        # 막지 않으면 교전 시작·cyan 끝이 몇 프레임마다 되풀이되고 자리 옮기기가 굶는다
        off = {'enemy_seen': True, 'enemy_yaw': 0.0, 'enemy_pitch': 8.0, 'reticle_state': 'cyan'}

        def ended():
            rig = Rig(FakeCard(yield_ms=50))                                       # 사이버펑크 카드 값(양보가 짧다)
            rig.bb.set('combat_since_ns', 0)
            rig.observe(0, **off)
            self.assertTrue(rig.cond())                                            # 처음에는 돌아 겨눈다
            rig.begin()
            self.assertEqual([i.kind for i in rig.tick()[1]], ['move'])
            status, sent = rig.step(**{**off, 'enemy_pitch': 0.0})                 # 겨눴더니 청록
            self.assertEqual(status, S)
            self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'cyan')
            self.assertEqual(rig.bb.get('combat_cyan_end_ns'), int(rig.t_ms * MS))
            return rig

        rig = ended()
        end_ms = rig.t_ms
        rig.observe(1000, **off)                                                   # 양보 시간(50 ms)이 지나도
        self.assertFalse(rig.cond())
        rig.observe(1000, **off)
        self.assertFalse(rig.cond())
        rig.observe(end_ms + CYAN_GRACE_MS + 1 - rig.t_ms, **off)                  # cyan_grace_ms 뒤에는 다시 겨눈다
        self.assertTrue(rig.cond())
        for xh in ('red', 'unknown', MISSING):                                     # 청록이 아니면 바로 겨눈다
            with self.subTest(xh):
                rig = ended()
                rig.observe(1000, **{**off, 'reticle_state': xh})
                self.assertTrue(rig.cond())
        rig = ended()
        rig.bb.set('combat_since_ns', int((rig.t_ms + 1) * MS))                    # 앞 전투의 cyan 끝은 세지 않는다
        rig.observe(1000, **off)
        self.assertTrue(rig.cond())

    def test_relocating_is_not_interrupted_by_cyan_targets(self):
        # 리뷰 P2: 옆걸음이 표적을 조준선 밖으로 밀면 교전·마름모 돌기가 자리 옮기기를 끊었다. 빨강이면 끊고 쏜다
        off = {'enemy_seen': True, 'enemy_yaw': 8.0, 'enemy_pitch': 0.0, 'reticle_state': 'cyan'}
        cover = {'enemy_seen': False, 'enemy_cover': True, 'enemy_cover_yaw': 20.0, 'reticle_state': 'cyan'}
        for running, episode, xh, want in ((True, 0, 'cyan', False), (False, 0, 'cyan', True), (True, 5, 'cyan', True),
                                           (True, 0, 'red', True), (True, 0, 'unknown', True)):
            with self.subTest(running=running, episode=episode, xh=xh):
                rig = Rig()
                rig.bb.set('combat_since_ns', 0)
                rig.bb.set('combat_relocate', {'episode': episode, 'n': 1, 'strafes': 1, 'running': running,
                                               'last_end_ns': None})
                rig.observe(0, **{**off, 'reticle_state': xh})
                self.assertEqual(rig.cond(), want)
                rig.observe(**{**cover, 'reticle_state': xh})
                self.assertEqual(cover_turn_ready(rig.make_ctx()), want)

    def test_cyan_never_opens_a_closed_gate(self):
        # 청록 문은 막기만 한다: 피격 없음·전투 꺼짐·체력 0은 빨강이어도 그대로 닫힌다
        for over in ({'combat': False}, {'hp': 0}, {'state': 'dying'}):
            for xh in ('red', 'cyan', 'unknown'):
                with self.subTest(over=over, xh=xh):
                    rig = self.chev()
                    self.see(rig, dt_ms=0, reticle_state=xh, good_age_ms=0, **over)
                    self.assertFalse(chevron_engageable(rig.make_ctx()))
        rig = self.chev()
        rig.observe(0, reticle_state='red', **CHEV)
        rig.bb.set('chevron_track', {'frame_id': rig.frame, 'n': 2, 'x': 0.52, 'y': 0.4})
        self.assertFalse(chevron_engageable(rig.make_ctx()))                       # 빨강이어도 최근 피격 없으면 쏘지 않는다


class CyanGuardPathTest(unittest.TestCase):
    """독립 리뷰 P1: 실제 guard(ReactiveSequence)는 매 틱 조건을 다시 본다. 겨눈 표적이 조준선 안에서 청록이면 enemy_engageable(_at_cover)이
    잎의 _judge(cyan)보다 먼저 거짓이 되어 잎은 halt(halted)로 끝났고 combat_cyan_end_ns가 안 쓰였다. 그러면 세로 되돌리기로 표적이
    다시 조준선 밖에 나가 교전 시작·halt가 몇 틱마다 되풀이됐다. 사이버펑크 카드 값(양보 50 ms, 유예 2500 ms)으로 맞춘다(FakeCard 기본 양보
    2500 ms는 재진입을 가린다)."""

    CARD = {'align_deg': 5, 'engage_ms': 6000, 'yield_ms': 50, 'cyan_grace_ms': 2500}      # games/cyberpunk2077 mission.combat

    def tree(self, chevron):
        registry = Registry()
        register_combat_leaves(registry)
        names = ('chevron_engageable', 'engage_chevron') if chevron else ('enemy_engageable', 'engage_enemy')
        spec = trees.guard('mission_combat', trees.cond(names[0]), trees.timeout(6500, trees.act(names[1])))
        return load_tree(spec, registry, {})

    @staticmethod
    def look(rig, chevron, pitch, dt_ms=100, reticle='cyan', gone=False):
        """조준선 색 reticle에서 표적의 세로 각이 pitch인 관측 하나(gone이면 표적이 한 프레임 안 보인다). 갈매기표는
        MissionMonitor가 쓰는 chevron_track·hit_ns도 흉내 낸다."""
        if chevron:
            rig.observe(dt_ms, **{**CHEV, 'enemy_chevron_pitch': pitch, 'reticle_state': reticle,
                                  'enemy_chevron': not gone})
            rig.bb.set('chevron_track', {'frame_id': rig.frame, 'n': 2, 'x': 0.52, 'y': 0.4})
            rig.bb.set('hit_ns', int((rig.t_ms - 500) * MS))
        else:
            rig.observe(dt_ms, enemy_pitch=pitch, reticle_state=reticle, enemy_seen=not gone)

    @staticmethod
    def tick(rig, node):
        rig.sent.clear()
        status = node.tick(rig.make_ctx())
        return status, list(rig.sent)

    def test_cyan_end_through_the_guard_blocks_a_restart_loop(self):
        for chevron in (False, True):
            with self.subTest(chevron=chevron):
                rig = Rig(FakeCard(**self.CARD))
                rig.bb.set('combat_since_ns', 0)
                node = self.tree(chevron)
                self.look(rig, chevron, 8.0, 0)                                     # 세로로 어긋난 표적: 돌아 겨눈다
                status, sent = self.tick(rig, node)
                self.assertIs(status, R)
                self.assertEqual([i.kind for i in sent], ['move'])
                self.look(rig, chevron, 0.0)                                        # 겨눴더니 청록: 가드가 먼저 거짓이 되어 halt
                status, sent = self.tick(rig, node)
                self.assertIs(status, F)
                self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'halted')
                end_ns = int(rig.t_ms * MS)
                self.assertEqual(rig.bb.get('combat_cyan_end_ns'), end_ns)           # 이 길로도 cyan 끝이 기록된다
                self.assertEqual([i.kind for i in sent], ['move'])                  # 세로는 되돌린다(그래서 표적이 다시 어긋난다)
                while rig.t_ms < end_ns / MS + CYAN_GRACE_MS:                        # 양보(50 ms)가 지나도 유예 안에서는 다시 겨누지 않는다
                    self.look(rig, chevron, 8.0)
                    status, sent = self.tick(rig, node)
                    self.assertIs(status, F)
                    self.assertEqual(sent, [])
                self.assertEqual(len(rig.kinds('engage_start')), 1)
                self.look(rig, chevron, 8.0)                                        # 유예가 지나면 다시 겨눈다
                status, sent = self.tick(rig, node)
                self.assertIs(status, R)
                self.assertEqual(len(rig.kinds('engage_start')), 2)

    def test_one_missing_frame_does_not_end_an_exposed_engagement(self):
        # 리뷰 P1: 게임은 조준선이 적 위가 아니면 늘 청록이고 해골은 한 프레임씩 빠진다. 빠졌다고 가드가 닫혀 cyan 끝이 찍히면
        # 조준선 밖 표적까지 2.5초 막혀 lost_ms 이어 가기가 죽는다
        for chevron in (False, True):
            with self.subTest(chevron=chevron):
                rig = Rig(FakeCard(**self.CARD))
                rig.bb.set('combat_since_ns', 0)
                node = self.tree(chevron)
                self.look(rig, chevron, 8.0, 0, reticle='unknown')                  # 노출된 적: 돌던 중
                status, sent = self.tick(rig, node)
                self.assertIs(status, R)
                self.assertEqual([i.kind for i in sent], ['move'])
                self.look(rig, chevron, 0.0, reticle='cyan', gone=True)             # 조준선이 청록이 되고 표적이 한 프레임 빠졌다
                status, sent = self.tick(rig, node)
                self.assertIs(status, R)
                self.assertEqual(rig.kinds('engage_end'), [])
                self.assertIsNone(rig.bb.get('combat_cyan_end_ns'))
                self.look(rig, chevron, 8.0, reticle='cyan')                        # 다시 보였는데 조준선 밖: 계속 돌아 겨눈다
                status, sent = self.tick(rig, node)
                self.assertIs(status, R)
                self.assertEqual(len(rig.kinds('engage_start')), 1)
                self.assertEqual(rig.kinds('engage_end'), [])
                self.assertIsNone(rig.bb.get('combat_cyan_end_ns'))
                self.look(rig, chevron, 0.0, reticle='cyan')                        # 겨눴더니 정렬된 청록: 이때는 닫히고 찍힌다
                status, sent = self.tick(rig, node)
                self.assertIs(status, F)
                self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'halted')
                self.assertEqual(rig.bb.get('combat_cyan_end_ns'), int(rig.t_ms * MS))

    def test_halt_with_no_target_uses_the_last_judged_observation(self):
        for name, first, want in (('last judged aligned', {'reticle_state': 'red'}, True),
                                  ('last judged off the reticle', {'enemy_pitch': 8.0, 'reticle_state': 'unknown'}, False)):
            with self.subTest(name):
                rig = Rig(FakeCard(**self.CARD))
                rig.bb.set('combat_since_ns', 0)
                rig.observe(0, **first)
                rig.begin()
                rig.tick()                                                          # 판단한다: 정렬이면 쏘고 아니면 돈다
                rig.observe(100, enemy_seen=False, reticle_state='cyan')            # 표적이 빠진 청록 프레임에서 다른 가지가 끊는다
                rig.halt()
                self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'halted')
                self.assertEqual(rig.bb.get('combat_cyan_end_ns') is not None, want)

    def test_halt_stamps_the_cyan_end_only_when_the_aimed_spot_is_cover(self):
        cases = (('aimed at cover', {}, None, False, True),
                 ('no target (never judged)', {'enemy_seen': False}, None, False, False),
                 ('target off the reticle', {'enemy_pitch': 8.0}, None, False, False),
                 ('red reticle', {'reticle_state': 'red'}, None, False, False),
                 ('unknown reticle', {'reticle_state': 'unknown'}, None, False, False),
                 ('cyan right after red or a hit marker (no grace)', {}, 1000, False, True),
                 ('another engagement leaf took over', {}, None, True, False))
        for name, sig, good_age, superseded, want in cases:
            with self.subTest(name):
                rig = Rig(FakeCard(**self.CARD))
                rig.bb.set('combat_since_ns', 0)
                rig.observe(0)
                rig.begin()
                rig.observe(100, **{'reticle_state': 'cyan', **sig})
                if good_age is not None:
                    rig.bb.set('aim_good_ns', int((rig.t_ms - good_age) * MS))
                if superseded:
                    rig.bb.set('combat_engage', dict(rig.state(), owner=-1))
                rig.halt()
                self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'halted')
                self.assertEqual(rig.bb.get('combat_cyan_end_ns') is not None, want)


class CyanHoldFineAimTest(unittest.TestCase):
    """12-05 Head U5d: 57차 20261205-224529는 조준선이 청록(엄폐물·배경 위)인데 갈매기표 발사가 6발 나갔다. 청록은 프레임마다 깜박였고
    (243.10 청록, 243.20~243.53 모름, 243.63 청록, 243.73 모름; 150.1초도 같다) 모름 틱에 쏘았다. 표적은 조준선에서 yaw -2.2, pitch +2.2~3.1도 비껴
    있었는데 align_deg 5 안이라 바로 쏘았다(작은 먼 적에서 2~3도 비켜 배경을 쏨). 마지막 판독이 청록이면(붙든 청록, CYAN_HOLD_MS) 어떤 잎도 쏘지 않고,
    FINE_ALIGN_DEG보다 비킨 표적은 쏘지 않은 채 미세 조준하고 빨강이 된 뒤 쏜다. 청록 판독을 bb.reticle_last에 쓰는 일은 see가 MissionMonitor처럼 흉내 낸다."""

    CARD = {'align_deg': 5, 'engage_ms': 6000, 'yield_ms': 50, 'cyan_grace_ms': 2500}
    OFF = (-2.25, 2.18)                                  # 57차 243.3초 표적의 조준선에서 벗어난 각(yaw, pitch)
    LEAVES = (('EngageChevron', True), ('EngageEnemy', False))

    def rig(self, chevron, track_look=False, **over):
        rig = Rig(FakeCard(**{**self.CARD, **over}), track_look=track_look)
        if chevron:
            rig.leaf = EngageChevron()
        return rig

    @staticmethod
    def see(rig, chevron, aim=(0.0, 0.0), reticle='unknown', dt_ms=100, **sig):
        """aim(yaw, pitch)에 표적이 있고 조준선이 reticle인 관측 하나. 갈매기표는 chevron_track·hit_ns도, 조준선은 reticle_red_streak(빨강 연속 수)를,
        청록·빨강이면 reticle_last도 쓴다."""
        prev = rig.bb.get('reticle_red_streak')
        run = prev['n'] if isinstance(prev, dict) and prev.get('frame_id') == rig.frame else 0
        yaw, pitch = aim
        if chevron:
            rig.observe(dt_ms, **{**CHEV, 'enemy_chevron_yaw': yaw, 'enemy_chevron_pitch': pitch, 'reticle_state': reticle, **sig})
            rig.bb.set('chevron_track', {'frame_id': rig.frame, 'n': 2, 'x': 0.52, 'y': 0.4})
            rig.bb.set('hit_ns', int((rig.t_ms - 500) * MS))
        else:
            rig.observe(dt_ms, enemy_yaw=yaw, enemy_pitch=pitch, reticle_state=reticle, **sig)
        run = run + 1 if reticle == 'red' else 0
        rig.bb.set('reticle_red_streak', {'n': run, 'frame_id': rig.frame, 't_ns': int(rig.t_ms * MS)})
        if reticle in ('cyan', 'red'):
            rig.bb.set('reticle_last', {'state': reticle, 'frame_id': rig.frame, 't_ns': int(rig.t_ms * MS), 'n': run})

    def test_flickering_cyan_then_unknown_does_not_fire_and_aims_finely(self):
        # (a)(h) 57차 243.3초: 청록 관측 다음 모름 관측, 같은 표적. 탭 없이 미세 조준 move만 나간다
        for name, chevron in self.LEAVES:
            with self.subTest(name):
                rig = self.rig(chevron)
                self.see(rig, chevron, self.OFF, 'cyan', dt_ms=0)
                self.assertTrue(chevron_engageable(rig.make_ctx()) if chevron else rig.cond())   # 가드가 열려 미세 조준을 한다
                rig.begin()
                status, sent = rig.tick()
                self.assertEqual((taps(sent), len(moves(sent)), status), ([], 1, R))
                self.see(rig, chevron, self.OFF, 'unknown')
                status, sent = rig.tick()
                self.assertEqual((taps(sent), len(moves(sent)), status), ([], 1, R))
                self.assertEqual(rig.kinds('fire_chevron'), [])
                self.assertEqual(rig.kinds('engage_end'), [])

    def test_a_new_engagement_on_an_unknown_tick_after_cyan_does_not_fire(self):
        # (b) 57차 150.1초: 앞 교전이 끝난 뒤 청록 관측, 이어 모름 관측에서 새 교전이 시작된다. 첫 틱에 탭이 없다
        for name, chevron in self.LEAVES:
            for aim, label, track in (((0.0, 0.0), 'on the reticle', False), (self.OFF, 'off the reticle', False),
                                      ((0.0, 0.0), 'on the reticle', True), (self.OFF, 'off the reticle', True)):
                with self.subTest(leaf=name, aim=label, track_look=track):
                    rig = self.rig(chevron, track_look=track)
                    self.see(rig, chevron, (0.0, 0.0), 'red', dt_ms=0)
                    rig.begin()
                    self.assertEqual(len(taps(rig.tick()[1])), 1)                  # 앞 교전은 쏘고
                    rig.halt()                                                    # 다른 가지가 끊었다
                    self.see(rig, chevron, aim, 'cyan', dt_ms=300)                  # 쏜 지 250 ms 넘게 지난 청록 관측
                    self.see(rig, chevron, aim, 'unknown')                          # 모름 관측에서 새 교전이 시작된다
                    rig.leaf = EngageChevron() if chevron else EngageEnemy()
                    rig.begin()
                    status, sent = rig.tick()
                    self.assertEqual(taps(sent), [])
                    self.assertEqual(len(rig.kinds('fire_chevron')), 1 if chevron else 0)   # 앞 교전의 한 발뿐

    def test_the_lock_carries_into_the_next_engagement_after_the_pitch_undo(self):
        # 리뷰 P1 교전 경계: 교전 A가 청록 미세 조준 뒤 cyan으로 끝나며 세로를 되돌리면(last_look_ns > 청록 t_ns) 붙든 청록이 풀린다.
        # 200 ms 뒤 모름 틱에 새 교전 B가 시작돼도 쏘지 않는다(bb.combat_cyan_lock). 빨강 2연속이면 풀리고(U5e), CYAN_HOLD_MS 뒤에는 지금처럼 쏜다
        for name, chevron in self.LEAVES:
            for end in ('red', 'expire', 'red between', 'one red between'):
                with self.subTest(leaf=name, end=end):
                    rig = self.rig(chevron, track_look=True)
                    self.see(rig, chevron, self.OFF, 'cyan', dt_ms=0)
                    rig.begin()
                    rig.advance(10)
                    self.assertEqual(len(moves(rig.tick()[1])), 1)                      # A: 미세 조준
                    self.see(rig, chevron, (0.5, 0.5), 'cyan', dt_ms=150)
                    rig.advance(10)                                                   # 청록 프레임을 찍은 뒤 판단·송신
                    status, sent = rig.tick()                                         # A: 엄폐물, cyan으로 끝나며 세로를 되돌린다
                    self.assertEqual((taps(sent), status), ([], S))
                    self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'cyan')
                    self.assertGreater(rig.last_look_ns, rig.bb.get('reticle_last')['t_ns'])   # 붙든 청록은 풀렸다
                    self.see(rig, chevron, (-0.5, 2.1), 'unknown', dt_ms=200)
                    rig.leaf = EngageChevron() if chevron else EngageEnemy()
                    rig.begin()
                    status, sent = rig.tick()                                         # B 첫 모름 틱: 쏘지 않고 미세 조준
                    self.assertEqual((taps(sent), len(moves(sent)), status), ([], 1, R))
                    self.see(rig, chevron, (0.3, 0.2), 'unknown', dt_ms=150)
                    status, sent = rig.tick()                                         # FINE 안 모름: 기다린다
                    self.assertEqual((taps(sent), moves(sent), status), ([], [], R))
                    if end == 'red':
                        self.see(rig, chevron, (0.3, 0.2), 'red', dt_ms=150)
                        self.assertEqual(taps(rig.tick()[1]), [])                       # 빨강 한 관측으로는 풀지도 쏘지도 않는다
                        self.see(rig, chevron, (0.3, 0.2), 'red', dt_ms=150)
                    elif end in ('red between', 'one red between'):                   # 교전 사이에 모니터만 본 빨강 2연속도 잠금을 푼다
                        rig.halt()
                        if end == 'red between':
                            self.see(rig, chevron, (0.3, 0.2), 'red', dt_ms=150)
                        self.see(rig, chevron, (0.3, 0.2), 'red', dt_ms=150)
                        self.see(rig, chevron, (0.3, 0.2), 'unknown', dt_ms=150)
                        rig.leaf = EngageChevron() if chevron else EngageEnemy()
                        rig.begin()
                    else:
                        self.see(rig, chevron, (0.3, 0.2), 'unknown', dt_ms=150)
                        rig.leaf = EngageChevron() if chevron else EngageEnemy()      # 잠금이 CYAN_HOLD_MS 넘게 묵은 뒤 새 교전
                        self.see(rig, chevron, (0.3, 0.2), 'unknown', dt_ms=2100)
                        rig.begin()
                    self.assertEqual(len(taps(rig.tick()[1])), 0 if end == 'one red between' else 1)

    def test_held_cyan_is_released_by_a_look_after_the_cyan_frame(self):
        # (c) 그 청록 프레임 뒤에 시점을 돌렸으면(last_look_ns > 청록 t_ns) 돌린 뒤의 조준선은 다른 곳이라 붙들지 않는다
        for name, chevron in self.LEAVES:
            for looked, held in ((None, True), (-50, True), (0, True), (float('nan'), True), (10, False), (90, False)):
                with self.subTest(leaf=name, last_look_ns=looked):
                    rig = self.rig(chevron)
                    self.see(rig, chevron, (0.0, 0.0), 'cyan', dt_ms=0)             # 청록 t_ns = 0
                    if looked is not None:
                        rig.last_look_ns = looked if looked != looked else int(looked * MS)
                    self.see(rig, chevron, (0.3, 0.2), 'unknown', dt_ms=200)        # 시점 이동이 가라앉은 뒤의 모름 + FINE 안
                    self.assertTrue(chevron_engageable(rig.make_ctx()) if chevron else rig.cond())   # 지금 모름이라 가드는 닫지 않는다
                    rig.begin()
                    status, sent = rig.tick()
                    self.assertEqual(len(taps(sent)), 0 if held else 1)
                    if held:                                                      # 붙든 청록: 쏘지 않고 기다린다(끝내지도, cyan 끝을 찍지도 않는다)
                        self.assertEqual((status, rig.kinds('engage_end')), (R, []))
                        self.assertIsNone(rig.bb.get('combat_cyan_end_ns'))

    def test_held_cyan_expires_after_cyan_hold_ms(self):
        # (d) CYAN_HOLD_MS가 지나면 풀린다(경계 포함). 청록 t_ns가 지금보다 뒤이거나 모르면 붙들지 않는다
        for name, chevron in self.LEAVES:
            for age_ms, held in ((0, True), (CYAN_HOLD_MS - 1, True), (CYAN_HOLD_MS, True), (CYAN_HOLD_MS + 1, False), (-1, False)):
                with self.subTest(leaf=name, age_ms=age_ms):
                    rig = self.rig(chevron)
                    self.see(rig, chevron, (0.0, 0.0), 'unknown', dt_ms=max(age_ms, 0))
                    rig.bb.set('reticle_last', {'state': 'cyan', 'frame_id': 1, 't_ns': int((rig.t_ms - age_ms) * MS)})
                    rig.begin()
                    self.assertEqual(len(taps(rig.tick()[1])), 0 if held else 1)
        for bad in (None, 'x', {'state': 'cyan'}, {'state': 'cyan', 't_ns': None}, {'state': 'cyan', 't_ns': float('nan')},
                    {'state': 'red', 't_ns': 0}, {'state': 'unknown', 't_ns': 0}):
            with self.subTest(last=bad):
                rig = self.rig(False)
                self.see(rig, False, (0.0, 0.0), 'unknown', dt_ms=0)
                rig.bb.set('reticle_last', bad)
                rig.begin()
                self.assertEqual(len(taps(rig.tick()[1])), 1)                      # 붙들 수 없는 판독이면 지금처럼 모름은 쏜다

    def test_red_now_fires_even_if_cyan_is_held(self):
        # (e) 지금 관측이 빨강이면 붙든 청록과 상관없이 쏜다
        for name, chevron in self.LEAVES:
            with self.subTest(name):
                rig = self.rig(chevron)
                self.see(rig, chevron, (0.0, 0.0), 'cyan', dt_ms=0)
                self.see(rig, chevron, (0.3, 0.2), 'red')
                rig.bb.set('reticle_last', {'state': 'cyan', 'frame_id': rig.frame, 't_ns': int((rig.t_ms - 100) * MS)})   # 붙든 청록이 남아 있어도
                self.assertTrue(chevron_engageable(rig.make_ctx()) if chevron else rig.cond())
                rig.begin()
                self.assertEqual(len(taps(rig.tick()[1])), 1)
        rig = Rig(FakeCard(reticle_red={'streak': 2}))                            # fire_reticle_red는 그대로 지금 관측 빨강만 본다
        rig.observe(0, enemy_seen=False, reticle_state='red')
        rig.bb.set('reticle_red_streak', {'n': 2, 'frame_id': rig.frame, 't_ns': 0})
        rig.bb.set('reticle_last', {'state': 'cyan', 'frame_id': rig.frame - 1, 't_ns': 0})
        self.assertIs(fire_reticle_red(rig.make_ctx()), S)
        self.assertEqual(len(taps(rig.all_sent)), 1)

    def test_fine_aim_flow_turns_on_cyan_then_fires_on_red(self):
        # (f) 청록 + 표적 2.2도 -> move만, 빨강 + 표적 0.2도 한 관측은 기다리고(U5e) 두 번째 -> 탭 1, fire_chevron의 reticle 'red'
        rig = self.rig(True)
        self.see(rig, True, (-2.2, 2.2), 'cyan', dt_ms=0)
        rig.begin()
        status, sent = rig.tick()
        self.assertEqual(([i.kind for i in sent], status), (['move'], R))
        self.assertEqual(rig.kinds('fire_chevron'), [])
        self.see(rig, True, (-0.2, 0.2), 'red')
        status, sent = rig.tick()
        self.assertEqual((sent, status), ([], R))
        self.see(rig, True, (-0.2, 0.2), 'red')
        status, sent = rig.tick()
        self.assertEqual(([i.kind for i in sent], status), (['tap'], R))
        self.assertEqual([d['reticle'] for s, k, d in rig.events if k == 'fire_chevron'], ['red'])

    def test_fire_chevron_reports_the_reticle_of_the_firing_tick(self):
        for reticle, want in (('red', 'red'), ('unknown', 'unknown'), (MISSING, 'none'), (None, 'none'), (5, 'none')):
            with self.subTest(reticle=reticle):
                rig = self.rig(True)
                rig.observe(0, **{**CHEV, 'reticle_state': reticle})
                rig.bb.set('chevron_track', {'frame_id': rig.frame, 'n': 2, 'x': 0.52, 'y': 0.4})
                rig.bb.set('hit_ns', int((rig.t_ms - 500) * MS))
                rig.begin()
                rig.tick()
                self.assertEqual([d['reticle'] for s, k, d in rig.events if k == 'fire_chevron'], [want])

    def test_cyan_with_the_target_inside_fine_still_ends_as_cyan(self):
        # (g) 지금 청록 + 표적 FINE 이내 -> 쏘지 않고 cyan으로 끝(기존 동작). 붙든 청록만으로는 끝내지 않는다(아래 held 시험)
        for name, chevron in self.LEAVES:
            for now in ('cyan',):
                for aim in ((0.0, 0.0), (1.0, -1.0), (-0.5, 0.9)):
                    with self.subTest(leaf=name, now=now, aim=aim):
                        rig = self.rig(chevron)
                        self.see(rig, chevron, aim, 'cyan', dt_ms=0)
                        self.assertFalse(chevron_engageable(rig.make_ctx()) if chevron else rig.cond())
                        rig.begin()
                        status, sent = rig.tick()
                        self.assertEqual((taps(sent), status), ([], S))
                        self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'cyan')
                        self.assertIsNotNone(rig.bb.get('combat_cyan_end_ns'))

    def test_guard_opens_for_off_fine_targets_and_closes_inside_fine_on_cyan(self):
        # (i) 지금 청록 + 표적 2.2도면 가드가 열리고(미세 조준) 0.5도면 닫힌다. 지금 모름이면 붙든 청록이어도 늘 열린다(닫으면 cyan 끝이 찍힌다, 리뷰 P2)
        for now in ('cyan', 'unknown'):
            for aim, want in ((self.OFF, True), ((0.5, 0.5), False), ((1.1, 0.0), True), ((0.0, 1.1), True)):
                with self.subTest(now=now, aim=aim):
                    chev = self.rig(True)
                    self.see(chev, True, aim, 'cyan', dt_ms=0)
                    skull = self.rig(False)
                    self.see(skull, False, aim, 'cyan', dt_ms=0)
                    if now == 'unknown':
                        self.see(chev, True, aim, 'unknown')
                        self.see(skull, False, aim, 'unknown')
                    want_now = want if now == 'cyan' else True
                    self.assertIs(chevron_engageable(chev.make_ctx()), want_now)
                    self.assertIs(enemy_engageable(skull.make_ctx()), want_now)

    def test_lock_outlives_the_leafs_own_look_and_waits_inside_fine_until_red(self):
        # 리뷰 P1: 실제 런타임은 캡처 -> 판단 -> 송신이라 잎이 돌리면 last_look_ns가 청록 프레임 t_ns보다 커져 붙든 청록이 풀린다.
        # 그 뒤 모름 프레임에서 표적이 1.5도 남았다고 쏘면 안 된다: 청록 잠금이 빨강까지 잇는다
        for name, chevron in self.LEAVES:
            with self.subTest(name):
                rig = self.rig(chevron, track_look=True)
                self.see(rig, chevron, self.OFF, 'cyan', dt_ms=0)
                rig.begin()
                rig.advance(10)                                                   # 청록 프레임을 찍은 뒤 판단·송신
                status, sent = rig.tick()
                self.assertEqual((taps(sent), len(moves(sent)), status), ([], 1, R))
                self.assertGreater(rig.last_look_ns, rig.bb.get('reticle_last')['t_ns'])   # 붙든 청록은 이미 풀렸다
                self.see(rig, chevron, (1.5, 0.0), 'unknown', dt_ms=150)             # 가라앉은 모름 프레임, 표적 1.5도
                status, sent = rig.tick()
                self.assertEqual((taps(sent), len(moves(sent)), status), ([], 1, R))   # 쏘지 않고 다시 미세 조준
                self.see(rig, chevron, (0.5, 0.0), 'unknown', dt_ms=150)             # FINE 안: 기다린다
                status, sent = rig.tick()
                self.assertEqual((taps(sent), moves(sent), status), ([], [], R))
                self.assertEqual(rig.kinds('engage_end'), [])
                self.assertIsNone(rig.bb.get('combat_cyan_end_ns'))
                self.see(rig, chevron, (0.2, 0.0), 'red', dt_ms=150)                 # 빨강 한 관측: 아직 기다린다(U5e)
                status, sent = rig.tick()
                self.assertEqual((taps(sent), moves(sent), status), ([], [], R))
                self.see(rig, chevron, (0.2, 0.0), 'red', dt_ms=150)                 # 빨강 2연속: 잠금이 풀리고 쏜다
                status, sent = rig.tick()
                self.assertEqual(len(taps(sent)), 1)
                self.assertEqual(len(rig.kinds('engage_end')), 0)
                self.see(rig, chevron, (0.2, 0.0), 'unknown', dt_ms=300)             # 빨강 뒤 모름은 잠금 없이 지금처럼 쏜다
                self.assertEqual(len(taps(rig.tick()[1])), 1)

    def test_background_cyan_before_turning_to_a_far_target_does_not_lock(self):
        # 먼 표적(10도)으로 돌기 전 조준선 청록은 배경이라 표적과 무관하다: 잠그지 않는다. 돈 뒤(붙든 청록은 시점 이동으로 풀림) 모름 + 조준선 안이면 지금처럼 쏜다
        for name, chevron in self.LEAVES:
            with self.subTest(name):
                rig = self.rig(chevron, track_look=True)
                self.see(rig, chevron, (10.0, 0.0), 'cyan', dt_ms=0)
                rig.begin()
                rig.advance(10)
                status, sent = rig.tick()
                self.assertEqual((taps(sent), len(moves(sent)), status), ([], 1, R))   # 돌기만 한다
                self.see(rig, chevron, (0.5, 0.0), 'unknown', dt_ms=150)
                status, sent = rig.tick()
                self.assertEqual(len(taps(sent)), 1)

    def test_pitch_cap_ends_as_cyan_on_cyan_and_waits_on_unknown(self):
        # 리뷰 P2-1: 세로 상한에 닿아 미세 조준 move가 dx=dy=0이면 쏘지도 끝나지도 않고 engage_ms 동안 RUNNING으로 남았다
        for name, chevron in self.LEAVES:
            def capped():
                rig = self.rig(chevron, track_look=True, max_pitch_deg=2.0)
                self.see(rig, chevron, (0.0, 5.0), 'cyan', dt_ms=0)                # 세로 5도: 상한 2도까지 돌아 누적이 상한에 닿는다
                rig.begin()
                status, sent = rig.tick()
                self.assertEqual((taps(sent), len(moves(sent)), status), ([], 1, R))
                return rig
            with self.subTest(leaf=name, now='cyan'):
                rig = capped()
                self.see(rig, chevron, (0.0, 2.0), 'cyan', dt_ms=150)             # FINE 밖(pitch 2도)이지만 보낼 move가 없다
                status, sent = rig.tick()
                self.assertEqual((taps(sent), status), ([], S))
                self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'cyan')
                self.assertIsNotNone(rig.bb.get('combat_cyan_end_ns'))
            with self.subTest(leaf=name, now='unknown'):                           # 잠긴 모름은 끝내지 않고 기다린다
                rig = capped()
                self.see(rig, chevron, (0.0, 2.0), 'unknown', dt_ms=150)
                status, sent = rig.tick()
                self.assertEqual((taps(sent), moves(sent), status), ([], [], R))
                self.assertEqual(rig.kinds('engage_end'), [])

    def test_held_cyan_alone_keeps_the_guard_open_and_never_stamps_a_cyan_end(self):
        # 리뷰 P2-2: 붙든 청록(지금은 모름)만으로 가드를 닫거나 cyan·cyan_halt로 끝내면 combat_cyan_end_ns가 찍혀 2.5초 유예까지 막힌다.
        # 시점 회전 없이 걸어 들어온 정당한 표적도 막힌다
        for name, chevron in self.LEAVES:
            with self.subTest(name):
                rig = self.rig(chevron, track_look=True)
                rig.bb.set('combat_since_ns', 0)
                self.see(rig, chevron, (0.0, 0.0), 'cyan', dt_ms=0)
                self.see(rig, chevron, (0.5, 0.0), 'unknown')                       # 붙든 청록 + 지금 모름 + FINE 안
                self.assertTrue(chevron_engageable(rig.make_ctx()) if chevron else rig.cond())
                rig.begin()
                status, sent = rig.tick()
                self.assertEqual((taps(sent), status), ([], R))                     # 쏘지 않는다
                self.assertEqual(rig.kinds('engage_end'), [])                       # cyan으로 끝나지 않는다
                self.assertIsNone(rig.bb.get('combat_cyan_end_ns'))
                rig.halt()
                self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'halted')
                self.assertIsNone(rig.bb.get('combat_cyan_end_ns'))                 # cyan_halt 스탬프도 없다
                self.see(rig, chevron, (0.5, 0.0), 'unknown', dt_ms=1000)           # 유예가 없으니 그 표적을 다시 겨눌 수 있다(양보 뒤)
                self.assertTrue(chevron_engageable(rig.make_ctx()) if chevron else rig.cond())

    def test_unknown_after_red_is_not_locked_even_with_an_old_cyan_in_the_same_engagement(self):
        # 잠금은 이어진 빨강이 푼다: 청록 -> 빨강 2관측 -> 모름이면 쏜다(리뷰 P1의 반대쪽 경계, U5e)
        rig = self.rig(False, track_look=True)
        self.see(rig, False, self.OFF, 'cyan', dt_ms=0)
        rig.begin()
        self.assertEqual(len(moves(rig.tick()[1])), 1)
        self.see(rig, False, (0.0, 0.0), 'red', dt_ms=150)
        self.assertEqual(taps(rig.tick()[1]), [])
        self.see(rig, False, (0.0, 0.0), 'red', dt_ms=150)
        self.assertEqual(len(taps(rig.tick()[1])), 1)
        self.see(rig, False, (0.0, 0.0), 'unknown', dt_ms=300)
        self.assertEqual(len(taps(rig.tick()[1])), 1)

    def test_fine_is_capped_by_a_smaller_align_deg(self):
        # align_deg가 FINE보다 작으면 min이라 그쪽 기준이다: 0.8도 표적은 align 0.5 밖이라 청록이어도 그냥 돌고(가드 열림), 0.4도는 cyan으로 끝난다
        for aim, want in (((0.8, 0.0), True), ((0.4, 0.0), False)):
            with self.subTest(aim=aim):
                rig = self.rig(False, align_deg=0.5)
                self.see(rig, False, aim, 'cyan', dt_ms=0)
                self.assertIs(rig.cond(), want)

    def test_unknown_without_a_held_cyan_still_fires(self):
        # 붙든 청록이 없으면(판독 없음·빨강뿐) 모름은 지금처럼 쏜다
        for name, chevron in self.LEAVES:
            with self.subTest(name):
                rig = self.rig(chevron)
                self.see(rig, chevron, self.OFF, 'unknown', dt_ms=0)
                self.assertTrue(chevron_engageable(rig.make_ctx()) if chevron else rig.cond())
                rig.begin()
                self.assertEqual(len(taps(rig.tick()[1])), 1)

    def test_halt_stamps_the_cyan_end_by_the_fine_aim(self):
        # 가드가 먼저 닫혀 halt로 끝날 때도 FINE 기준이다: 청록이어도 2.2도 비킨 표적은 엄폐물로 치지 않아 cyan 끝을 찍지 않는다
        for aim, want in ((self.OFF, False), ((0.5, 0.5), True)):
            with self.subTest(aim=aim, target_visible=True):
                rig = self.rig(False)
                rig.bb.set('combat_since_ns', 0)
                self.see(rig, False, aim, 'unknown', dt_ms=0)
                rig.begin()
                self.see(rig, False, aim, 'cyan')
                rig.halt()
                self.assertEqual(rig.bb.get('combat_cyan_end_ns') is not None, want)
            with self.subTest(aim=aim, target_visible=False):                      # 표적이 안 보이면 마지막으로 판단한 관측의 표적
                rig = self.rig(False)
                rig.bb.set('combat_since_ns', 0)
                self.see(rig, False, aim, 'red', dt_ms=0)
                rig.begin()
                rig.tick()
                rig.observe(100, enemy_seen=False, reticle_state='cyan')
                rig.halt()
                self.assertEqual(rig.bb.get('combat_cyan_end_ns') is not None, want)


class CyanUnlockStreakTest(unittest.TestCase):
    """12-05 Head U5e: 59차는 조준선이 100 ms 안에 빨강과 청록으로 깜박여 청록 잠금(U5d)이 빨강 한 관측에 풀리고 갈매기표·교전 발사가 청록 위로
    나갔다. 잠금이 켜져 있으면 빨강이 연속 cyan_unlock_streak(기본 2)관측이어야 풀고 쏜다. 잠금이 없으면 빨강 한 관측에 쏜다."""

    CARD = CyanHoldFineAimTest.CARD
    OFF = CyanHoldFineAimTest.OFF
    LEAVES = CyanHoldFineAimTest.LEAVES
    rig = CyanHoldFineAimTest.rig
    see = staticmethod(CyanHoldFineAimTest.see)

    def locked(self, chevron, **over):
        """비킨 표적의 청록에서 미세 조준하며 잠긴 교전."""
        rig = self.rig(chevron, **over)
        self.see(rig, chevron, self.OFF, 'cyan', dt_ms=0)
        rig.begin()
        status, sent = rig.tick()
        self.assertEqual((taps(sent), len(moves(sent)), status), ([], 1, R))
        return rig

    def look(self, rig, chevron, reticle, aim=(0.2, 0.0), dt_ms=150):
        self.see(rig, chevron, aim, reticle, dt_ms=dt_ms)
        return rig.tick()

    def test_locked_one_red_waits_and_two_fire(self):
        for name, chevron in self.LEAVES:
            with self.subTest(name):
                rig = self.locked(chevron)
                status, sent = self.look(rig, chevron, 'red')
                self.assertEqual((sent, status), ([], R))
                self.assertEqual(rig.kinds('engage_end'), [])
                self.assertIsNotNone(rig.bb.get('combat_cyan_lock'))
                status, sent = self.look(rig, chevron, 'red')
                self.assertEqual((len(taps(sent)), status), (1, R))
                self.assertIsNone(rig.bb.get('combat_cyan_lock'))
                self.assertEqual(len(rig.kinds('fire_chevron')), 1 if chevron else 0)

    def test_locked_one_red_off_fine_only_aims_finely(self):
        for name, chevron in self.LEAVES:
            with self.subTest(name):
                rig = self.locked(chevron)
                status, sent = self.look(rig, chevron, 'red', aim=(1.5, 0.0))
                self.assertEqual((taps(sent), len(moves(sent)), status), ([], 1, R))

    def test_without_a_lock_one_red_fires(self):
        for name, chevron in self.LEAVES:
            with self.subTest(name):
                rig = self.rig(chevron)
                self.see(rig, chevron, (0.2, 0.0), 'red', dt_ms=0)
                rig.begin()
                self.assertEqual(len(taps(rig.tick()[1])), 1)

    def test_one_red_fires_once_cyan_is_older_than_the_hold(self):
        # 빨강-모름이 번갈아 와 연속 2를 못 채워도, 청록이 2초 넘게 안 보였으면 빨강 한 관측에 쏜다(리뷰 P2)
        for name, chevron in self.LEAVES:
            with self.subTest(name):
                rig = self.locked(chevron)
                for reticle in ('red', 'unknown') * 7:
                    self.assertEqual(taps(self.look(rig, chevron, reticle)[1]), [], reticle)
                self.assertEqual(len(taps(self.look(rig, chevron, 'red')[1])), 1)

    def test_an_unknown_between_reds_counts_again(self):
        for name, chevron in self.LEAVES:
            with self.subTest(name):
                rig = self.locked(chevron)
                for reticle in ('red', 'unknown', 'red', 'cyan'):
                    self.see(rig, chevron, self.OFF, reticle, dt_ms=150)
                    self.assertEqual(taps(rig.tick()[1]), [], reticle)
                self.assertEqual(taps(self.look(rig, chevron, 'red')[1]), [])
                self.assertEqual(len(taps(self.look(rig, chevron, 'red')[1])), 1)

    def test_a_streak_of_another_frame_does_not_unlock(self):
        for streak in (None, {'n': 5}, {'n': 5, 'frame_id': -1}, {'n': '5', 'frame_id': None}):
            with self.subTest(streak=streak):
                rig = self.locked(False)
                self.see(rig, False, (0.2, 0.0), 'red', dt_ms=150)
                rig.bb.set('reticle_red_streak', streak)
                self.assertEqual(taps(rig.tick()[1]), [])

    def test_the_next_engagement_after_a_guard_cyan_end_needs_two_reds(self):
        # 실제 트리: FINE 안 청록은 잎의 _judge에 닿기 전에 가드가 닫는다(halted + cyan_halt). 이 길로 끝나도 다음 교전의 첫 빨강은 쏘지 않는다
        for name, chevron in self.LEAVES:
            for need, shots in ((2, (1, 0, 0, 0, 0, 1)), (1, (1, 0, 1, 0, 1, 1))):
                with self.subTest(leaf=name, cyan_unlock_streak=need):
                    rig = self.rig(chevron, cyan_unlock_streak=need)
                    rig.bb.set('combat_since_ns', 0)
                    node = CyanGuardPathTest.tree(self, chevron)
                    got = []
                    for k, reticle in enumerate(('red', 'cyan', 'red', 'cyan', 'red', 'red')):
                        self.see(rig, chevron, (0.0, 0.0), reticle, dt_ms=300 if k else 0)
                        got.append(len(taps(CyanGuardPathTest.tick(rig, node)[1])))
                    self.assertEqual(tuple(got), shots)

    def test_the_real_monitor_and_tree_through_a_flicker(self):
        rig = self.rig(False)
        mon = MissionMonitor(rig.card, lambda *a: None)
        node = CyanGuardPathTest.tree(self, False)
        got = []
        for reticle in ('red', 'cyan', 'red', 'cyan', 'red', 'unknown', 'red', 'red', 'unknown'):
            rig.observe(300, reticle_state=reticle)
            mon.update(rig.bb.snapshot(), int(rig.t_ms * MS), rig.bb)
            got.append(len(taps(CyanGuardPathTest.tick(rig, node)[1])))
        self.assertEqual(got, [1, 0, 0, 0, 0, 0, 0, 1, 1])                  # 이어진 빨강 뒤 모름은 잠금 없이 지금처럼 쏜다

    def test_card_value_sets_the_count_and_bad_values_fall_back_to_two(self):
        for value, need in ((1, 1), (2, 2), (3, 3), (3.0, 3), (0, 2), (-1, 2), (1.5, 2), ('3', 2), (None, 2), (True, 2), (MISSING, 2)):
            with self.subTest(cyan_unlock_streak=value):
                rig = self.locked(False, **({} if value is MISSING else {'cyan_unlock_streak': value}))
                got = [len(taps(self.look(rig, False, 'red', dt_ms=300)[1])) for _ in range(need)]
                self.assertEqual(got, [0] * (need - 1) + [1])

    def test_fire_reticle_red_ignores_the_lock(self):
        rig = Rig(FakeCard(reticle_red={'streak': 2}, cyan_unlock_streak=3))
        rig.observe(0, enemy_seen=False, reticle_state='red')
        rig.bb.set('combat_cyan_lock', {'episode': None, 't_ns': 0})
        rig.bb.set('reticle_red_streak', {'n': 2, 'frame_id': rig.frame, 't_ns': 0})
        self.assertIs(fire_reticle_red(rig.make_ctx()), S)
        self.assertEqual(len(taps(rig.all_sent)), 1)


class AmmoGateTest(unittest.TestCase):
    """U5 탄약(43차: 탄약이 빈 뒤에도 발사를 163발 눌렀다): MissionMonitor가 쓰는 bb.ammo_empty가 True 그 자체면 두 교전 문이 닫히고,
    bb.ammo_empty이거나 bb.ammo_reload_until_ns 전이면 잎은 탭하지 않고 교전을 잇는다."""

    @staticmethod
    def rig(chevron):
        rig = Rig()
        rig.leaf = EngageChevron() if chevron else EngageEnemy()
        return rig

    @staticmethod
    def look(rig, chevron, dt_ms=100):
        if chevron:
            rig.observe(dt_ms, **CHEV)
            rig.bb.set('chevron_track', {'frame_id': rig.frame, 'n': 2, 'x': 0.52, 'y': 0.4})
            rig.bb.set('hit_ns', int((rig.t_ms - 500) * MS))
        else:
            rig.observe(dt_ms)

    def test_empty_closes_both_gates_only_when_true_itself(self):
        for empty, want in ((True, False), (False, True), (None, True), (1, True), (MISSING, True)):
            with self.subTest(empty=empty):
                for chevron in (False, True):
                    rig = self.rig(chevron)
                    self.look(rig, chevron, 0)
                    if empty is not MISSING:
                        rig.bb.set('ammo_empty', empty)
                    gate = chevron_engageable if chevron else enemy_engageable
                    self.assertEqual(gate(rig.make_ctx()), want, chevron)

    def test_empty_taps_nothing_but_the_engagement_continues(self):
        for chevron in (False, True):
            with self.subTest(chevron=chevron):
                rig = self.rig(chevron)
                self.look(rig, chevron, 0)
                rig.bb.set('ammo_empty', True)
                rig.begin()
                for _ in range(8):
                    status, sent = rig.tick()
                    self.assertIs(status, R)
                    self.assertEqual(taps(sent), [])
                    self.look(rig, chevron)
                self.assertEqual(rig.kinds('engage_end'), [])
                self.assertEqual(rig.state()['shots'], 0)
                self.assertIsNone(rig.bb.get('combat_fire_ns'))
                rig.bb.set('ammo_empty', False)                                      # 탄약이 생기면 쏜다
                status, sent = rig.tick()
                self.assertEqual(len(taps(sent)), 1)

    def test_reload_wait_taps_nothing_until_it_passes(self):
        for chevron in (False, True):
            with self.subTest(chevron=chevron):
                rig = self.rig(chevron)
                self.look(rig, chevron, 0)
                rig.bb.set('ammo_reload_until_ns', 500 * MS)
                gate = chevron_engageable if chevron else enemy_engageable
                self.assertTrue(gate(rig.make_ctx()))                                # 재장전 대기는 문을 닫지 않는다(교전은 이어진다)
                rig.begin()
                tapped_at = []
                for _ in range(8):
                    status, sent = rig.tick()
                    self.assertIs(status, R)
                    if taps(sent):
                        tapped_at.append(int(rig.t_ms))
                    self.look(rig, chevron)
                self.assertEqual(tapped_at, [500])                                   # 대기가 끝난 틱에 쏘고 다음은 발사 간격(250 ms) 뒤


class ReticleRedTest(unittest.TestCase):
    """12-05 Head U5c(main-detect D2: 쏜 순간 조준선 빨강이면 0.35초 안 명중 65%, 청록 3%): 해골·갈매기표가 없어도 전투 신호가 True인
    gameplay에서 조준선 빨강이 연속 streak관측이면 발사 간격마다 fire_key를 탭한다. 청록·탄약·체력 0 문은 그대로 닫힌다.
    MissionMonitor가 쓰는 bb.reticle_red_streak는 look이 흉내 낸다(monitor 쪽 규칙은 test_mission_monitor)."""

    @staticmethod
    def rig(streak=2, **over):
        return Rig(FakeCard(reticle_red={'streak': streak}, **over))

    @staticmethod
    def look(rig, n=2, dt_ms=100, **sig):
        """해골 없이 조준선 빨강인 관측 하나. n은 MissionMonitor가 쓴 연속 수."""
        rig.observe(dt_ms, **{'enemy_seen': False, 'reticle_state': 'red', **sig})
        rig.bb.set('reticle_red_streak', {'n': n, 'frame_id': rig.frame, 't_ns': int(rig.t_ms * MS)})

    @staticmethod
    def fire(rig):
        rig.sent.clear()
        return fire_reticle_red(rig.make_ctx()), list(rig.sent)

    @staticmethod
    def ready(rig) -> bool:
        return reticle_red_ready(rig.make_ctx())

    def test_registers_the_condition_and_an_instant_action(self):
        registry = Registry()
        register_combat_leaves(registry)
        self.assertIsNotNone(registry.get_condition('reticle_red_ready'))
        spec = registry.get_action('fire_reticle_red')
        self.assertTrue(spec.instant)
        self.assertIs(spec.impl, fire_reticle_red)
        self.assertEqual(RETICLE_STREAK, 2)

    def test_one_red_observation_taps_nothing_two_tap_once(self):
        rig = self.rig()
        self.look(rig, n=1)
        self.assertFalse(self.ready(rig))
        status, sent = self.fire(rig)
        self.assertIs(status, F)
        self.assertEqual(sent, [])
        self.assertIsNone(rig.bb.get('combat_fire_ns'))
        self.assertEqual(rig.kinds('fire_reticle_red'), [])
        self.look(rig, n=2)
        self.assertTrue(self.ready(rig))
        status, sent = self.fire(rig)
        self.assertIs(status, S)
        self.assertEqual(len(sent), 1)
        tap = sent[0]
        self.assertEqual((tap.kind, tap.key, tap.ms, tap.tag), ('tap', FIRE, 80, 'fire'))
        self.assertEqual(rig.bb.get('combat_fire_ns'), int(rig.t_ms * MS))
        self.assertEqual(rig.kinds('fire_reticle_red'), [('bt', 'fire_reticle_red', {'streak': 2})])
        self.look(rig, n=5, dt_ms=300)                                         # 연속 수가 더 길면 그 수를 사건에 싣는다
        self.assertEqual(len(taps(self.fire(rig)[1])), 1)
        self.assertEqual(rig.kinds('fire_reticle_red')[-1][2], {'streak': 5})

    def test_works_with_no_skull_and_with_a_skull(self):
        for skull in (False, True):
            with self.subTest(skull=skull):
                rig = self.rig()
                self.look(rig, enemy_seen=skull)
                self.assertTrue(self.ready(rig))
                self.assertEqual(len(taps(self.fire(rig)[1])), 1)

    def test_card_streak_sets_the_threshold_and_bad_values_fall_back_to_two(self):
        rig = self.rig(streak=3)
        self.look(rig, n=2)
        self.assertFalse(self.ready(rig))
        self.look(rig, n=3)
        self.assertTrue(self.ready(rig))
        rig = self.rig(streak=1)
        self.look(rig, n=1)
        self.assertTrue(self.ready(rig))
        for bad in (0, -1, 1.5, '3', None, True):
            with self.subTest(streak=bad):
                rig = self.rig(streak=bad)
                self.look(rig, n=1)
                self.assertFalse(self.ready(rig))
                self.look(rig, n=2)
                self.assertTrue(self.ready(rig))
        rig = Rig(FakeCard(reticle_red={}))                                    # 절은 있고 streak가 없으면 기본 2
        self.look(rig, n=1)
        self.assertFalse(self.ready(rig))
        self.look(rig, n=2)
        self.assertTrue(self.ready(rig))

    def test_without_the_card_clause_nothing_fires(self):
        for clause in (MISSING, None, 2, [2], 'streak'):
            with self.subTest(clause=clause):
                rig = Rig(FakeCard()) if clause is MISSING else Rig(FakeCard(reticle_red=clause))
                self.look(rig, n=9)
                self.assertFalse(self.ready(rig))
                status, sent = self.fire(rig)
                self.assertIs(status, F)
                self.assertEqual(sent, [])
                self.assertEqual(rig.kinds('fire_reticle_red'), [])

    def test_missing_enemy_marker_or_hud_or_bad_fire_key_keeps_it_off(self):
        for card in (FakeCard(reticle_red={}, enemy_marker=False), FakeCard(reticle_red={}, combat_hud=False),
                     FakeCard(reticle_red={}, mission=False), FakeCard(reticle_red={}, fire_key='w'),
                     FakeCard(reticle_red={}, fire_key=None)):
            rig = Rig(card)
            self.look(rig, n=5)
            self.assertFalse(self.ready(rig))
            self.assertEqual(self.fire(rig), (F, []))

    def test_stale_or_malformed_streak_does_not_fire(self):
        rig = self.rig()
        self.look(rig)
        for streak in (None, 5, 'x', {'n': 2}, {'frame_id': rig.frame}, {'n': '2', 'frame_id': rig.frame},
                       {'n': 2, 'frame_id': rig.frame - 1}, {'n': 2, 'frame_id': None}, {'n': True, 'frame_id': rig.frame}):
            with self.subTest(streak=streak):
                rig.bb.set('reticle_red_streak', streak)
                self.assertFalse(self.ready(rig))
                self.assertEqual(self.fire(rig), (F, []))

    def test_same_frame_counts_once_with_the_real_monitor(self):
        rig = self.rig()
        mon = MissionMonitor(rig.card, lambda *a: None)

        def feed():
            mon.update(rig.bb.snapshot(), int(rig.t_ms * MS), rig.bb)

        rig.observe(100, enemy_seen=False, reticle_state='red')
        for _ in range(3):                                                     # 같은 frame_id를 틱마다 다시 먹인다
            feed()
        self.assertEqual(rig.bb.get('reticle_red_streak')['n'], 1)
        self.assertFalse(self.ready(rig))
        self.assertEqual(self.fire(rig), (F, []))
        rig.observe(100, enemy_seen=False, reticle_state='red')
        feed()
        self.assertEqual(rig.bb.get('reticle_red_streak')['n'], 2)
        self.assertTrue(self.ready(rig))
        self.assertEqual(len(taps(self.fire(rig)[1])), 1)
        rig.observe(100, enemy_seen=False, reticle_state='cyan')               # 청록 한 번이 끊는다
        feed()
        self.assertEqual(rig.bb.get('reticle_red_streak')['n'], 0)
        self.assertFalse(self.ready(rig))
        rig.observe(100, enemy_seen=False, reticle_state='red')
        feed()
        self.assertFalse(self.ready(rig))                                      # 다시 1부터

    def test_every_closed_gate_taps_nothing(self):
        def belief(cls):
            return lambda r: r.set_class(cls)
        cases = [
            ('combat off', None, {'combat': False}), ('combat missing', None, {'combat': MISSING}),
            ('combat 1', None, {'combat': 1}), ('combat None', None, {'combat': None}),
            ('combat text', None, {'combat': 'True'}),
            ('menu belief', belief('menu'), {}), ('dialog belief', belief('dialog'), {}),
            ('forbidden belief', belief('forbidden'), {}), ('unknown belief', belief('unknown'), {}),
            ('forbidden flag', lambda r: r.bb.set('forbidden', True), {}),
            ('menu obs', None, {'state': 'menu'}), ('unknown obs', None, {'state': 'zzz'}),
            ('dying belief', belief('dead'), {}), ('dying obs', None, {'state': 'dying'}),
            ('hp zero', None, {'hp': 0}), ('hp negative', None, {'hp': -2}), ('hp_dead flag', lambda r: dead_by_hp(r), {}),
            ('ammo empty', lambda r: r.bb.set('ammo_empty', True), {}),
            ('reloading', lambda r: r.bb.set('ammo_reload_until_ns', 10_000 * MS), {}),
            ('cyan', None, {'reticle_state': 'cyan'}), ('unknown reticle', None, {'reticle_state': 'unknown'}),
            ('reticle missing', None, {'reticle_state': MISSING}), ('reticle None', None, {'reticle_state': None}),
        ]
        for label, setup, sig in cases:
            with self.subTest(label):
                rig = self.rig()
                if setup is not None:
                    setup(rig)
                self.look(rig, **sig)
                self.assertFalse(self.ready(rig))
                status, sent = self.fire(rig)
                self.assertIs(status, F)
                self.assertEqual(sent, [])
                self.assertEqual(rig.all_sent, [])
                self.assertIsNone(rig.bb.get('combat_fire_ns'))
                self.assertEqual(rig.kinds('fire_reticle_red'), [])

    def test_ammo_gate_only_closes_on_true_itself_and_reload_wait_ends(self):
        for empty in (False, None, 1, 0):
            with self.subTest(empty=empty):
                rig = self.rig()
                rig.bb.set('ammo_empty', empty)
                self.look(rig)
                self.assertTrue(self.ready(rig))
        rig = self.rig()
        rig.bb.set('ammo_reload_until_ns', 150 * MS)
        self.look(rig)                                                         # 100 ms: 재장전 대기
        self.assertEqual(self.fire(rig), (F, []))
        self.look(rig)                                                         # 200 ms: 대기가 끝났다
        self.assertEqual(len(taps(self.fire(rig)[1])), 1)

    def test_fire_interval_is_shared_with_the_engagement_leaves(self):
        rig = self.rig()
        self.look(rig)                                                         # 100 ms
        rig.bb.set('combat_fire_ns', 50 * MS)                                  # 교전 잎이 50 ms에 쐈다(간격 250 ms)
        status, sent = self.fire(rig)
        self.assertIs(status, S)                                               # 탭 없이 SUCCESS: 가지를 쥔다
        self.assertEqual(sent, [])
        self.assertEqual(rig.bb.get('combat_fire_ns'), 50 * MS)
        self.assertEqual(rig.kinds('fire_reticle_red'), [])
        self.look(rig, dt_ms=199)                                              # 299 ms: 249 ms 지남
        self.assertEqual(self.fire(rig), (S, []))
        self.look(rig, dt_ms=1)                                                # 300 ms: 정확히 간격
        status, sent = self.fire(rig)
        self.assertEqual(len(taps(sent)), 1)
        self.assertEqual(rig.bb.get('combat_fire_ns'), 300 * MS)

    def test_follows_a_shot_the_engagement_leaf_just_made(self):
        rig = self.rig()
        rig.ready()                                                            # 해골이 조준선 한가운데
        status, sent = rig.step(100)
        self.assertEqual(len(taps(sent)), 1)                                   # 교전 잎이 100 ms에 쐈다
        self.assertEqual(rig.bb.get('combat_fire_ns'), 100 * MS)
        self.look(rig)                                                         # 200 ms: 해골이 사라지고 조준선만 빨강
        self.assertEqual(self.fire(rig), (S, []))
        self.look(rig, dt_ms=200)                                              # 400 ms: 300 ms 지남
        self.assertEqual(len(taps(self.fire(rig)[1])), 1)

    @staticmethod
    def chev_look(rig, dt_ms=100):
        """갈매기표 교전 잎이 쏠 수 있는 관측(연속 2관측, 최근 피격)."""
        rig.observe(dt_ms, **CHEV)
        rig.bb.set('chevron_track', {'frame_id': rig.frame, 'n': 2, 'x': 0.52, 'y': 0.4})
        rig.bb.set('hit_ns', int((rig.t_ms - 500) * MS))

    def test_engagement_leaves_wait_for_the_interval_after_a_reticle_red_tap(self):
        # 리뷰 P2: 빨강 탭 직후 해골이 정렬돼도(또는 갈매기표가 잡혀도) 발사 간격(250 ms) 전에는 쏘지 않고, 지나면 한 발 쏜다
        for chevron in (False, True):
            with self.subTest(chevron=chevron):
                rig = self.rig()
                self.look(rig)                                                 # 100 ms
                self.assertEqual(len(taps(self.fire(rig)[1])), 1)
                self.assertEqual(rig.bb.get('combat_fire_ns'), 100 * MS)
                rig.leaf = EngageChevron() if chevron else EngageEnemy()
                tapped_at = []
                for k in range(4):                                             # 200·300·400·500 ms
                    if chevron:
                        self.chev_look(rig)
                    else:
                        rig.observe(100)                                       # 해골이 조준선 한가운데
                    if k == 0:
                        rig.begin()
                    status, sent = rig.tick()
                    self.assertIs(status, R)
                    if taps(sent):
                        tapped_at.append(int(rig.t_ms))
                self.assertEqual(tapped_at, [400])                             # 200·300 ms는 간격 안(0.1·0.2초), 400 ms는 0.3초
                self.assertEqual(rig.bb.get('combat_fire_ns'), 400 * MS)

    def test_skull_to_chevron_handover_keeps_the_interval(self):
        # 해골 잎이 쏜 뒤 갈매기표 잎이 넘겨받아도 마지막 발사에서 간격이 지나야 쏜다(자기 _last_fire_ns는 없다)
        rig = self.rig()
        rig.ready()
        status, sent = rig.step(100)
        self.assertEqual(len(taps(sent)), 1)                                   # 해골 잎이 100 ms에 쐈다
        rig.leaf = EngageChevron()
        tapped_at = []
        for k in range(4):                                                     # 200·300·400·500 ms
            self.chev_look(rig)
            if k == 0:
                rig.begin()
            status, sent = rig.tick()
            if taps(sent):
                tapped_at.append(int(rig.t_ms))
        self.assertEqual(tapped_at, [400])

    def test_the_later_of_own_and_shared_shot_time_sets_the_interval(self):
        rig = Rig(FakeCard(reticle_red={}))
        rig.ready()
        status, sent = rig.step(100)                                           # 자기 발사 100 ms
        self.assertEqual(len(taps(sent)), 1)
        rig.bb.set('combat_fire_ns', 250 * MS)                                 # 공유 시각이 더 늦다(다른 잎이 250 ms에 쐈다)
        rig.observe(100)                                                       # 200 ms
        self.assertEqual(taps(rig.tick()[1]), [])
        rig.observe(100)                                                       # 300 ms: 자기 기준으로는 200 ms지만 공유 기준 50 ms
        self.assertEqual(taps(rig.tick()[1]), [])
        rig.bb.set('combat_fire_ns', 10 * MS)                                  # 공유 시각이 더 이르면 자기 시각(100 ms)이 이긴다
        rig.observe(100)                                                       # 400 ms: 자기 기준 300 ms
        self.assertEqual(len(taps(rig.tick()[1])), 1)

    def test_taps_are_paced_by_the_interval_and_never_hold_or_move(self):
        rig = self.rig()
        tapped_at, statuses = [], []
        for _ in range(10):
            self.look(rig)
            status, sent = self.fire(rig)
            statuses.append(status)
            if sent:
                tapped_at.append(int(rig.t_ms))
        self.assertEqual(tapped_at, [100, 400, 700, 1000])
        self.assertEqual(set(statuses), {S})                                   # 간격 전에도 가지를 쥔다
        self.assertEqual({(i.kind, i.key, i.tag) for i in rig.all_sent}, {('tap', FIRE, 'fire')})
        self.assertEqual(len(rig.kinds('fire_reticle_red')), 4)
        self.assertEqual(fire_intents(rig.all_sent), rig.all_sent)

    def test_card_fire_values_are_used(self):
        rig = self.rig(fire_ms=120, fire_interval_ms=1000)
        self.look(rig)
        tap = taps(self.fire(rig)[1])[0]
        self.assertEqual(tap.ms, 120)
        self.look(rig, dt_ms=900)
        self.assertEqual(self.fire(rig), (S, []))
        self.look(rig, dt_ms=100)
        self.assertEqual(len(taps(self.fire(rig)[1])), 1)

    def test_refused_tap_is_a_failure_and_leaves_no_trace(self):
        rig = self.rig()
        rig.refuse = {'tap'}
        self.look(rig)
        status, sent = self.fire(rig)
        self.assertIs(status, F)
        self.assertIsNone(rig.bb.get('combat_fire_ns'))
        self.assertEqual(rig.kinds('fire_reticle_red'), [])

    def test_cyberpunk_card_values(self):
        card = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        self.assertEqual(card.mission()['combat']['reticle_red']['streak'], 2)
        rig = Rig(card)
        self.look(rig, n=1, state='gameplay')
        self.assertFalse(self.ready(rig))
        self.assertEqual(self.fire(rig), (F, []))
        self.look(rig, n=2, state='gameplay')
        self.assertTrue(self.ready(rig))
        status, sent = self.fire(rig)
        self.assertIs(status, S)
        self.assertEqual([(i.kind, i.key, i.ms, i.tag) for i in sent], [('hold', 'mouse_left', 270, 'fire')])   # U10: 카드 fire_hold
        self.assertEqual(rig.kinds('fire_reticle_red'), [('bt', 'fire_reticle_red', {'streak': 2})])
        self.look(rig, dt_ms=100, state='gameplay')                            # 누르는 동안
        self.assertEqual(self.fire(rig), (S, []))
        for label, kw in (('dying', {'state': 'dying'}), ('cyan', {'state': 'gameplay', 'reticle_state': 'cyan'}),
                          ('combat off', {'state': 'gameplay', 'combat': False}),
                          ('hp zero', {'state': 'gameplay', 'hp': 0})):
            with self.subTest(label):
                self.look(rig, dt_ms=500, **kw)
                self.assertFalse(self.ready(rig))
                self.assertEqual(self.fire(rig), (F, []))


if __name__ == '__main__':
    unittest.main()
