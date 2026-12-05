"""위협 대응 제어기 어댑터(agent.runtime.threat_leaves) 시험. 카드·입력·사건 전달은 모두 가짜다.

가장 중요한 시험: 발사 근거는 조준선 빨강 2연속과 정렬된 게임 적 표시(enemy_seen)뿐이고, §3.7의 문 하나라도 닫히면 코어가 달라고 해도 보내지 않는다.
시험: python -m unittest agent.tests.test_threat_leaves"""
import copy
import os
import unittest
from unittest import mock

from agent.bt import TickContext, load_tree
from agent.bt.registry import Registry
from agent.contracts import Belief, Blackboard, Observation, Status
from agent.control import threat
from agent.runtime import threat_leaves
from agent.runtime.mission_firehold import fire_hold_guard
from agent.runtime.threat_leaves import (REPLACED, ThreatControl, _detections, _shift_box, register_threat_leaves,
                                         threat_active, threat_branches, threat_clause)
from agent.runtime.trees import act, cond, guard, timeout

S, F, R = Status.SUCCESS, Status.FAILURE, Status.RUNNING
MS = 1_000_000
FIRE = 'mouse_left'
T0_MS = 100_000                                        # bb의 지난 시각(음수 안 되게)을 만들 여유
MISSING = object()

THREAT = {'policy': 'fight', 'enabled': True,
          'aim': {'deadzone_deg': 1.5, 'gain': 0.7, 'max_step_deg': 25, 'lag_ms': 60},
          'reverse': {'window_ms': 1000, 'min_deg': 5, 'confirm_deg': 8, 'confirm_obs': 2},
          'track': {'memory_ms': 2500, 'gate_deg': 8, 'iou': 0.3, 'dwell_ms': 700, 'switch_deg': 10,
                    'unconfirmed_ms': 3000, 'ignore_ms': 10000, 'max_age_ms': 250},
          'strafe': {'min_ms': 1100, 'max_ms': 1600, 'lease_ms': 300}}
COMBAT = {'fire_key': FIRE, 'fire_ms': 80, 'fire_interval_ms': 250, 'align_deg': 5.0, 'turn_gain': 0.7, 'pitch_scale': 1.0,
          'max_pitch_deg': 20, 'engage_ms': 6000, 'yield_ms': 50, 'lost_ms': 500,
          'survive': {'lost_ms': 1200, 'glitch_ms': 400, 'cyan_streak': 2}, 'fire_hold': {'ms': 270, 'gap_ms': 150},
          'reticle_red': {'streak': 2},
          'hit_turn': {'min_deg': 60, 'streak': 2, 'gap_ms': 4000, 'hold_ms': 1500, 'gain': 0.5, 'target_ms': 1000,
                       'behind_deg': 145, 'behind_gain': 1.0}}
RETREAT = {'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000}
GATE = {'after_combat_ms': 10000, 'threat_ms': 2000, 'confirm': 2, 'stale_ms': 5000, 'unknown_rest_ms': 3000}
CROUCH = {'key': 'c'}
CLASSES = {'play': 'gameplay', 'menu': 'menu', 'load': 'loading', 'dying': 'dead'}


class FakeCard:
    """threat: mission() 안의 절(MISSING이면 키 없음). raw: card.data['mission']['threat'](layer 병합 전 대처)."""

    def __init__(self, threat_spec=MISSING, raw=MISSING, combat=None, retreat=True, crouch=False, enemy_marker=True) -> None:
        mission = {'combat': copy.deepcopy(COMBAT if combat is None else combat), 'safety_gate': dict(GATE)}
        if retreat:
            mission['retreat'] = dict(RETREAT)
        if crouch:
            mission['crouch'] = dict(CROUCH)
        if threat_spec is not MISSING:
            mission['threat'] = copy.deepcopy(threat_spec)
        self._mission = mission
        self.data = {'mission': copy.deepcopy(mission)}
        if raw is not MISSING:
            self.data['mission']['threat'] = copy.deepcopy(raw)
        self._enemy_marker = {'hfov_deg': 80} if enemy_marker else None
        self._controls = {'look': {'units_per_degree': 10}, 'forward': {'key': 'w'}, 'left': {'key': 'a'},
                          'right': {'key': 'd'}}

    def mission(self):
        return copy.deepcopy(self._mission)

    def enemy_marker(self):
        return self._enemy_marker

    def combat_hud(self):
        return {'checks': []}

    def control(self, name):
        return self._controls.get(name)

    def state_class(self, state):
        return CLASSES.get(state, 'unknown')


def on_card(**kw) -> FakeCard:
    return FakeCard(threat_spec=THREAT, **kw)


class StubCore:
    """코어 대역: 늘 같은 Command를 내고 받은 Inputs를 모은다."""

    def __init__(self) -> None:
        self.cmd = threat.Command()
        self.inputs = []

    def step(self, inp):
        self.inputs.append(inp)
        return self.cmd

    def reset(self) -> None:
        pass

    def stats(self) -> dict:
        return {'tracks': 3, 'drops': 1}


CHEVRON = {'reticle_state': 'unknown', 'hp': 100, 'enemy_chevron': True, 'enemy_chevron_yaw': 0.0,
           'enemy_chevron_pitch': 0.0, 'enemy_chevron_x': 0.5, 'enemy_chevron_y': 0.45}


class Rig:
    """가짜 ctx. rig 자체가 Actuator다(TrackingActuator처럼 look_dx_total·last_look_ns·held를 둔다)."""

    def __init__(self, card=None) -> None:
        self.card = card or on_card()
        self.leaf = ThreatControl()
        self.bb = Blackboard()
        self.bb.set('belief', Belief('play', 'gameplay', 0, 1, 1.0))
        self.bb.set('frame_age_ms', 0)
        self.sent, self.all_sent, self.events = [], [], []
        self.refuse = set()                            # 거절할 의도 kind
        self.look_dx_total = 0
        self.last_look_ns = -10**18
        self._held = {}
        self.frame, self.t_ms = 0, T0_MS

    def now(self) -> int:
        return int(self.t_ms * MS)

    def ctx(self) -> TickContext:
        return TickContext(bb=self.bb, snap=self.bb.snapshot(), now_ns=self.now(), actuator=self,
                           emit=lambda src, kind, data: self.events.append((src, kind, dict(data))),
                           services={'card': self.card})

    # Actuator
    def send(self, intent) -> bool:
        if intent.problem() is not None or intent.kind in self.refuse:
            return False
        self.sent.append(intent)
        self.all_sent.append(intent)
        if intent.kind in ('tap', 'hold'):
            self._held[intent.key] = self.now() + intent.ms * MS
        elif intent.kind == 'release':
            self._held.pop(intent.key, None)
        elif intent.kind == 'move':
            self.look_dx_total += intent.dx
            self.last_look_ns = self.now()
        return True

    def held(self, now_ns) -> set:
        return {k for k, until in self._held.items() if until > now_ns}

    def release_all(self) -> None:
        self._held.clear()

    def stopped(self) -> bool:
        return False

    def observe(self, dt_ms=100, state='play', **sig) -> None:
        self.frame += 1
        self.t_ms += dt_ms
        signals = {'combat': True}
        for name, value in sig.items():
            if value is MISSING:
                signals.pop(name, None)
            else:
                signals[name] = value
        self.bb.set('obs', Observation(self.now(), self.frame, state, 1.0, signals))

    def red(self, n=2, frame=None) -> None:
        """MissionMonitor의 조준선 빨강 연속 수."""
        self.bb.set('reticle_red_streak', {'n': n, 'frame_id': self.frame if frame is None else frame, 't_ns': self.now()})

    def begin(self) -> None:
        self.leaf.start(self.ctx())

    def tick(self):
        self.sent.clear()
        status = self.leaf.tick(self.ctx())
        return status, list(self.sent)

    def halt(self) -> list:
        self.sent.clear()
        self.leaf.halt(self.ctx())
        return list(self.sent)

    def kinds(self, name) -> list:
        return [data for _, kind, data in self.events if kind == name]


def fire_intents(sent) -> list:
    return [i for i in sent if i.key == FIRE and i.kind in ('tap', 'hold')]


def moves(sent) -> list:
    return [i for i in sent if i.kind == 'move']


def keys(sent, *names) -> list:
    return [(i.kind, i.key) for i in sent if i.key in names]


SKULL = {'enemy_seen': True, 'enemy_yaw': 0.0, 'enemy_pitch': 0.0, 'enemy_x': 0.5, 'enemy_y': 0.4}


class Base(unittest.TestCase):
    def setUp(self) -> None:
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('QA_THREAT', None)


class StubBase(Base):
    """코어를 대역으로 바꾼다: 어댑터의 문과 입력만 본다."""

    def setUp(self) -> None:
        super().setUp()
        self.core = StubCore()
        patcher = mock.patch.object(threat_leaves.threat, 'ThreatCore', lambda params: self.core)
        patcher.start()
        self.addCleanup(patcher.stop)

    def started(self, card=None, **sig) -> Rig:
        rig = Rig(card)
        rig.observe(0, **sig)
        rig.begin()
        return rig


# ---------------------------------------------------------------- 카드 절·가지·조건

BRANCH_NAMES = ['mission_fire_hold', 'mission_crouch', 'mission_pitch', 'mission_draw', 'mission_weapon_switch', 'mission_reload',
                'mission_combat_posture', 'mission_skill', 'mission_heal', 'mission_breakaway', 'mission_combat',
                'mission_chevron', 'mission_reticle_red', 'mission_hit_turn', 'mission_hit_hold', 'mission_cover',
                'mission_retreat', 'mission_relocate', 'mission_combat_hold', 'mission_damage', 'mission_prompt']


def branch_list() -> list:
    return [guard(name, cond('bb_true', path='x'), act('noop')) for name in BRANCH_NAMES]


class ClauseTest(Base):
    def test_mission_clause_wins_over_raw_data(self):
        card = FakeCard(threat_spec=dict(THREAT, enabled=False), raw=THREAT)
        self.assertIs(threat_clause(card)['enabled'], False)

    def test_empty_or_missing_mission_clause_falls_back_to_raw_data(self):
        for spec in (MISSING, {}):
            with self.subTest(spec=spec):
                self.assertEqual(threat_clause(FakeCard(threat_spec=spec, raw=THREAT)), THREAT)

    def test_empty_everywhere_is_no_clause(self):
        for spec, raw in ((MISSING, MISSING), ({}, MISSING), ({}, {}), (MISSING, {})):
            with self.subTest(spec=spec, raw=raw):
                card = FakeCard(threat_spec=spec, raw=raw)
                self.assertIsNone(threat_clause(card))
                branches = branch_list()
                self.assertIs(threat_branches(card, branches), branches)

    def test_env_overrides_enabled_only_for_a_checked_clause(self):
        off = dict(THREAT, enabled=False)
        os.environ['QA_THREAT'] = '1'
        self.assertIs(threat_clause(FakeCard(threat_spec=off))['enabled'], True)
        self.assertIs(threat_clause(FakeCard(raw=off))['enabled'], True)
        bad = dict(off, policy='evade')
        self.assertIs(threat_clause(FakeCard(threat_spec=bad))['enabled'], False)
        self.assertIsNone(threat_clause(FakeCard()))
        self.assertIsNone(threat_clause(FakeCard(threat_spec={})))
        os.environ['QA_THREAT'] = '0'
        self.assertIs(threat_clause(FakeCard(threat_spec=off))['enabled'], False)


class BranchesTest(Base):
    def test_same_list_object_when_off(self):
        no_enabled = {k: v for k, v in THREAT.items() if k != 'enabled'}
        cases = {'no key': FakeCard(), 'disabled': FakeCard(threat_spec=dict(THREAT, enabled=False)),
                 'no enabled': FakeCard(threat_spec=no_enabled),
                 'evade': FakeCard(threat_spec=dict(THREAT, policy='evade')),
                 'check': FakeCard(threat_spec=dict(THREAT, aim={'gain': 5.0}))}
        for name, card in cases.items():
            with self.subTest(case=name):
                branches = branch_list()
                self.assertIs(threat_branches(card, branches), branches)
                self.assertEqual([b['name'] for b in branches], BRANCH_NAMES)

    def test_enabled_puts_mission_threat_after_breakaway(self):
        branches = branch_list()
        out = threat_branches(on_card(), branches)
        self.assertEqual([b['name'] for b in out],
                         ['mission_fire_hold', 'mission_crouch', 'mission_pitch', 'mission_draw', 'mission_weapon_switch',
                          'mission_reload', 'mission_heal', 'mission_breakaway', 'mission_threat', 'mission_damage',
                          'mission_prompt'])
        self.assertEqual(out[8], guard('mission_threat', cond('threat_active'), timeout(60_000, act('threat_control'))))
        self.assertEqual([b['name'] for b in branches], BRANCH_NAMES)           # 받은 목록은 그대로다
        self.assertFalse(REPLACED & {b['name'] for b in out})

    def test_env_switches_a_disabled_card_on(self):
        os.environ['QA_THREAT'] = '1'
        out = threat_branches(FakeCard(threat_spec=dict(THREAT, enabled=False)), branch_list())
        self.assertIn('mission_threat', [b['name'] for b in out])

    def test_without_combat_branch_nothing_changes(self):
        branches = [guard('mission_damage', cond('bb_true', path='x'), act('noop'))]
        self.assertIs(threat_branches(on_card(), branches), branches)


class ConditionTest(Base):
    def active(self, rig) -> bool:
        return threat_active(rig.ctx())

    def test_active_in_combat_gameplay(self):
        rig = Rig()
        rig.observe()
        self.assertTrue(self.active(rig))

    def test_false_without_clause_policy_or_config(self):
        cards = {'no key': FakeCard(), 'disabled': FakeCard(threat_spec=dict(THREAT, enabled=False)),
                 'evade': FakeCard(threat_spec=dict(THREAT, policy='evade')),
                 'check': FakeCard(threat_spec=dict(THREAT, aim={'gain': 5.0})),
                 'config': on_card(enemy_marker=False)}
        for name, card in cards.items():
            with self.subTest(case=name):
                rig = Rig(card)
                rig.observe()
                self.assertFalse(self.active(rig))

    def test_false_outside_live_combat(self):
        def menu(r): r.bb.set('belief', Belief('menu', 'menu', 0, 1, 1.0))
        def forbidden(r): r.bb.set('forbidden', True)
        def hp_dead(r): r.bb.set('hp_dead', True)
        def hold_out(r): r.bb.set('combat_seen_ns', r.now() - 46_000 * MS)
        cases = [({'combat': False}, None), ({'combat': MISSING}, None), ({'hp': 0}, None), ({}, menu), ({}, forbidden),
                 ({}, hp_dead), ({}, hold_out)]
        for i, (sig, setup) in enumerate(cases):
            with self.subTest(case=i):
                rig = Rig()
                rig.observe(**sig)
                if setup:
                    setup(rig)
                self.assertFalse(self.active(rig))

    def test_without_retreat_clause_there_is_no_hold_limit(self):
        rig = Rig(on_card(retreat=False))
        rig.observe()
        rig.bb.set('combat_seen_ns', rig.now() - 46_000 * MS)
        self.assertTrue(self.active(rig))


class GlitchTest(StubBase):
    def test_glitch_is_tolerated_only_while_running_and_nothing_is_sent(self):
        rig = Rig()
        rig.observe(0, state='load')
        self.assertFalse(threat_active(rig.ctx()))                       # 돌기 전에는 튐을 봐주지 않는다
        rig.observe()
        rig.begin()
        rig.tick()
        self.core.cmd = threat.Command(dyaw_deg=10.0, strafe='left', trigger='hold')
        steps = len(self.core.inputs)
        rig.observe(300, state='load')
        self.assertTrue(threat_active(rig.ctx()))
        self.assertEqual(rig.tick(), (R, []))
        self.assertEqual(len(self.core.inputs), steps)
        rig.observe(200, state='load')                                   # 마지막 gameplay 틱에서 500 ms
        self.assertFalse(threat_active(rig.ctx()))
        rig.halt()
        self.assertEqual(rig.kinds('ctrl_end')[0]['reason'], 'not_gameplay')


# ---------------------------------------------------------------- 발사 문(§3.7)

def _menu(r): r.bb.set('belief', Belief('menu', 'menu', 0, 1, 1.0))
def _forbidden(r): r.bb.set('forbidden', True)
def _stale(r): r.bb.set('frame_age_ms', 250)
def _hp_dead_flag(r): r.bb.set('hp_dead', True)
def _empty(r): r.bb.set('ammo_empty', True)
def _reloading(r): r.bb.set('ammo_reload_until_ns', r.now() + 500 * MS)
def _vehicle(r): r.bb.set('safety_gate', {'in_vehicle': True, 'in_vehicle_until_ns': r.now() + 1000 * MS})
def _holstered(r): r.bb.set('safety_gate', {'weapon_drawn': False, 'weapon_drawn_until_ns': r.now() + 1000 * MS})
def _unknown_long(r): r.bb.set('safety_gate', {'unknown_since_ns': r.now() - 4000 * MS})
def _held_cyan(r): r.bb.set('reticle_last', {'state': 'cyan', 't_ns': r.now() - 100 * MS, 'n': 0})
def _locked(r): r.bb.set('combat_cyan_lock', {'episode': None, 't_ns': r.now() - 100 * MS})
def _pressing(r): r.bb.set('fire_hold', {'active': True, 'key': FIRE, 't0_ns': r.now() - 50 * MS, 'ms': 270, 'owner': None,
                                         'end_ns': None})
def _gap(r): r.bb.set('fire_hold', {'active': False, 'end_ns': r.now() - 50 * MS})
def _key_down(r): r._held[FIRE] = r.now() + 100 * MS
def _just_fired(r): r.bb.set('combat_fire_ns', r.now() - 100 * MS)


class FireGateTest(StubBase):
    """코어 대역이 늘 쏘라고 해도 문 하나가 닫히면 아무 발사도 나가지 않는다."""

    def shoot(self, trigger, sig, setup=None, streak=2, streak_frame=None, card=None):
        rig = self.started(card, **sig)
        self.core.cmd = threat.Command(trigger=trigger)
        rig.observe(**sig)
        rig.red(streak, streak_frame)
        if setup:
            setup(rig)
        self.core.inputs.clear()
        status, sent = rig.tick()
        self.assertEqual(status, R)
        return rig, fire_intents(sent)

    def test_hold_baseline(self):
        rig, sent = self.shoot('hold', {'reticle_state': 'red'})
        self.assertEqual([(i.kind, i.ms) for i in sent], [('hold', 270)])
        state = rig.bb.get('fire_hold')
        self.assertTrue(state['active'])
        self.assertIsNone(state['owner'])
        self.assertEqual(rig.bb.get('combat_fire_ns'), rig.now())
        self.assertEqual(rig.kinds('ctrl_fire')[0]['mode'], 'hold')
        self.assertEqual(rig.kinds('ctrl_fire')[0]['why'], 'red')
        self.assertEqual(rig.bb.get('threat_ctrl')['shots'], 1)

    def test_each_closed_gate_blocks_the_hold(self):
        red = {'reticle_state': 'red'}
        cases = {
            '1 combat': dict(sig=dict(red, combat=False)), '1 belief': dict(sig=red, setup=_menu),
            '1 forbidden': dict(sig=red, setup=_forbidden), '2 frame': dict(sig=red, setup=_stale),
            '3 hp': dict(sig=dict(red, hp=0)), '3 hp_dead': dict(sig=red, setup=_hp_dead_flag),
            '4 empty': dict(sig=red, setup=_empty), '4 reload': dict(sig=red, setup=_reloading),
            '5 vehicle': dict(sig=red, setup=_vehicle), '5 holstered': dict(sig=red, setup=_holstered),
            '6 cyan': dict(sig={'reticle_state': 'cyan'}),
            '7 lock': dict(sig=red, setup=_locked, card=on_card(combat=dict(COMBAT, cyan_unlock_streak=3))),
            '8 streak': dict(sig=red, streak=1), '8 old frame': dict(sig=red, streak_frame=-1),
            '8 unknown': dict(sig={'reticle_state': 'unknown'}),
            '8 no reticle_red clause': dict(sig=red, card=on_card(combat={k: v for k, v in COMBAT.items() if k != 'reticle_red'})),
            '8 card streak 3': dict(sig=red, card=on_card(combat=dict(COMBAT, reticle_red={'streak': 3}))),
            '9 pressing': dict(sig=red, setup=_pressing), '9 gap': dict(sig=red, setup=_gap),
            '9 key down': dict(sig=red, setup=_key_down),
            '11 no hold clause': dict(sig=red, card=on_card(combat={k: v for k, v in COMBAT.items() if k != 'fire_hold'})),
        }
        for name, case in cases.items():
            with self.subTest(gate=name):
                rig, sent = self.shoot('hold', case['sig'], case.get('setup'), case.get('streak', 2),
                                       case.get('streak_frame'), case.get('card'))
                self.assertEqual(sent, [])
                self.assertEqual(rig.kinds('ctrl_fire'), [])
                self.assertFalse(any(i.hold_ok for i in self.core.inputs))

    def test_tap_baseline(self):
        rig, sent = self.shoot('tap', dict(SKULL, reticle_state='unknown'))
        self.assertEqual([(i.kind, i.ms, i.tag) for i in sent], [('tap', 80, 'fire')])
        self.assertTrue(self.core.inputs[-1].tap_ok)
        self.assertEqual(rig.kinds('ctrl_fire')[0]['why'], 'marker')
        self.assertEqual(rig.bb.get('combat_fire_ns'), rig.now())
        self.assertEqual(rig.bb.get('fire_hold')['end_ns'], rig.now() + 80 * MS)

    def test_each_closed_gate_blocks_the_tap(self):
        aim = dict(SKULL, reticle_state='unknown')
        cases = {
            '1 combat': dict(sig=dict(aim, combat=False)), '1 belief': dict(sig=aim, setup=_menu),
            '1 forbidden': dict(sig=aim, setup=_forbidden), '2 frame': dict(sig=aim, setup=_stale),
            '3 hp': dict(sig=dict(aim, hp=0)), '3 hp_dead': dict(sig=aim, setup=_hp_dead_flag),
            '4 empty': dict(sig=aim, setup=_empty), '4 reload': dict(sig=aim, setup=_reloading),
            '5 vehicle': dict(sig=aim, setup=_vehicle), '5 holstered': dict(sig=aim, setup=_holstered),
            '5 unknown long': dict(sig=aim, setup=_unknown_long),
            '6 cyan': dict(sig=dict(SKULL, reticle_state='cyan')), '6 held cyan': dict(sig=aim, setup=_held_cyan),
            '7 lock': dict(sig=aim, setup=_locked),
            '10 interval': dict(sig=aim, setup=_just_fired), '10 pressing': dict(sig=aim, setup=_pressing),
            'skull off aim': dict(sig=dict(aim, enemy_yaw=8.0)), 'skull low': dict(sig=dict(aim, enemy_pitch=-7.0)),
        }
        for name, case in cases.items():
            with self.subTest(gate=name):
                rig, sent = self.shoot('tap', case['sig'], case.get('setup'))
                self.assertEqual(sent, [])
                self.assertEqual(rig.kinds('ctrl_fire'), [])
                self.assertFalse(any(i.tap_ok for i in self.core.inputs))

    def test_red_streak_is_the_holds_job_not_a_tap(self):
        _, sent = self.shoot('tap', dict(SKULL, reticle_state='red'))
        self.assertEqual(sent, [])

    def test_aligned_cyan_sets_the_lock_and_only_continued_red_releases_it(self):
        rig = self.started(**dict(SKULL, reticle_state='cyan'))
        self.core.cmd = threat.Command(trigger='tap')
        rig.tick()
        self.assertIsNotNone(rig.bb.get('combat_cyan_lock'))
        rig.observe(**dict(SKULL, reticle_state='unknown'))
        self.assertEqual(fire_intents(rig.tick()[1]), [])
        rig.observe(**dict(SKULL, reticle_state='red'))
        rig.red(1)
        self.assertEqual(fire_intents(rig.tick()[1]), [])
        self.core.cmd = threat.Command(trigger='hold')
        rig.observe(**dict(SKULL, reticle_state='red'))
        rig.red(2)
        self.assertEqual([i.kind for i in fire_intents(rig.tick()[1])], ['hold'])
        self.assertIsNone(rig.bb.get('combat_cyan_lock'))

    def test_row_11_hold_guard_releases_our_hold(self):
        for sig, reason in (({'reticle_state': 'cyan'}, 'cyan'), ({'reticle_state': 'unknown'}, 'unknown'),
                            ({'reticle_state': 'red', 'combat': False}, 'combat_off')):
            with self.subTest(reason=reason):
                rig, _ = self.shoot('hold', {'reticle_state': 'red'})
                rig.sent.clear()
                rig.observe(**sig)
                fire_hold_guard(rig.ctx())
                self.assertEqual(keys(rig.sent, FIRE), [('release', FIRE)])
                self.assertEqual(rig.kinds('fire_hold')[-1]['reason'], reason)
        rig, _ = self.shoot('hold', {'reticle_state': 'red'})
        rig.observe(300, reticle_state='red')
        fire_hold_guard(rig.ctx())
        self.assertEqual(rig.kinds('fire_hold')[-1]['reason'], 'max')
        self.assertLessEqual(rig.kinds('fire_hold')[-1]['ms'], 280)

    def test_release_trigger_releases_the_hold(self):
        rig, _ = self.shoot('hold', {'reticle_state': 'red'})
        self.core.cmd = threat.Command(trigger='release')
        rig.observe(reticle_state='red')
        self.assertEqual(keys(rig.tick()[1], FIRE), [('release', FIRE)])
        self.assertEqual(rig.kinds('fire_hold')[-1]['reason'], 'ctrl')

    def test_detector_and_standard_targets_alone_never_fire(self):
        for reticle in ('unknown', 'cyan', MISSING):
            for trigger in ('hold', 'tap'):
                with self.subTest(reticle=reticle, trigger=trigger):
                    sig = {'reticle_state': reticle, 'enemy_seen': False, 'target_seen': True, 'target_yaw': 0.0,
                           'target_pitch': 0.0}
                    rig = self.started(**sig)
                    self.core.cmd = threat.Command(trigger=trigger)
                    for _ in range(5):
                        rig.observe(**sig)
                        rig.bb.set('obs', with_targets(rig, [detection(0.0, 0.0)]))
                        rig.tick()
                    self.assertEqual(fire_intents(rig.all_sent), [])
                    self.assertFalse(any(i.hold_ok or i.tap_ok for i in self.core.inputs))
                    self.assertFalse(any(s.hostile for i in self.core.inputs for s in i.seen))

    def chevron_shot(self, sig=None, hit_age_ms=0, streak=3, setup=None):
        """U3 문을 채운 갈매기표에 코어가 chevron 탭을 냈을 때 어댑터가 보낸 발사 의도."""
        sig = dict(CHEVRON, **(sig or {}))
        rig = self.started(**sig)
        rig.observe(**sig)
        if hit_age_ms is not None:
            rig.bb.set('hit_ns', rig.now() - hit_age_ms * MS)
        rig.bb.set('chevron_track', {'frame_id': rig.frame, 'n': streak, 'x': 0.5, 'y': 0.45})
        if setup:
            setup(rig)
        self.core.cmd = threat.Command(trigger='tap', why='chevron')
        return rig, fire_intents(rig.tick()[1])

    def test_chevron_tap_when_the_existing_gate_is_met(self):
        rig, sent = self.chevron_shot()
        self.assertEqual([(i.kind, i.ms, i.tag) for i in sent], [('tap', 80, 'fire')])
        self.assertEqual(rig.kinds('ctrl_fire')[0]['why'], 'chevron')
        mark = self.core.inputs[-1].seen[0]
        self.assertEqual((mark.src, mark.hostile), ('weak', True))

    def test_a_firing_chevron_keeps_its_own_aim_point_on_a_box(self):
        def boxed(rig):
            rig.bb.set('obs', with_targets(rig, [detection(1.0, 6.0)]))
        self.chevron_shot(setup=boxed)
        mark = self.core.inputs[-1].seen[0]
        self.assertEqual((mark.src, mark.yaw, mark.pitch), ('weak', 0.0, 0.0))
        self.assertIsNotNone(mark.box)

    def test_each_closed_gate_blocks_the_chevron_tap(self):
        cases = {
            'combat off': dict(sig={'combat': False}), 'hp unread': dict(sig={'hp': MISSING}), 'hp 0': dict(sig={'hp': 0}),
            'hp dead': dict(setup=_hp_dead_flag), 'no hit': dict(hit_age_ms=None), 'old hit': dict(hit_age_ms=3100),
            'streak 1': dict(streak=1), 'cyan': dict(sig={'reticle_state': 'cyan'}), 'locked': dict(setup=_locked),
            'menu': dict(setup=_menu), 'stale': dict(setup=_stale), 'empty': dict(setup=_empty),
            'interval': dict(setup=_just_fired), 'pressing': dict(setup=_pressing),
            'off aim': dict(sig={'enemy_chevron_yaw': 3.0}), 'low': dict(sig={'enemy_chevron_pitch': 3.0}),
            'skull seen': dict(sig={'enemy_seen': True, 'enemy_yaw': 20.0, 'enemy_pitch': 0.0}),
        }
        for name, case in cases.items():
            with self.subTest(gate=name):
                rig, sent = self.chevron_shot(**case)
                self.assertEqual(sent, [])
                self.assertFalse(self.core.inputs and self.core.inputs[-1].chevron_ok)


# ---------------------------------------------------------------- 입력 모으기

def detection(yaw, pitch, box=(0.45, 0.4, 0.55, 0.8), score=0.9) -> dict:
    return {'box': list(box), 'aim': [(box[0] + box[2]) / 2, box[1] + 0.1], 'score': score, 'label': 'person',
            'yaw_deg': yaw, 'pitch_deg': pitch}


def with_targets(rig, items, age_ms=0) -> Observation:
    obs = rig.bb.get('obs')
    signals = dict(obs.signals, targets={'t_ns': obs.t_ns - age_ms * MS, 'frame_id': obs.frame_id, 'items': items})
    return Observation(obs.t_ns, obs.frame_id, obs.state, obs.confidence, signals)


class ParamsTest(Base):
    def test_core_params_join_the_clause_and_the_rest_of_the_card(self):
        rig = Rig()
        rig.observe(0)
        rig.begin()
        p = rig.leaf._core.params
        self.assertEqual((p.gain, p.lag_ms, p.max_age_ms, p.strafe, p.lease_ms), (0.7, 60, 250, True, 300))
        self.assertEqual((p.hfov_deg, p.align_deg, p.max_pitch_deg), (80, 5, 20))
        self.assertEqual((p.hit_min_deg, p.hit_gain, p.hit_behind_gain, p.hit_gap_ms, p.seek_hold_ms, p.target_ms),
                         (60, 0.5, 1.0, 4000, 1500, 1000))


class InputsTest(StubBase):
    def seen_for(self, items=(), age_ms=0, **sig):
        rig = self.started(**sig)
        rig.observe(**sig)
        rig.bb.set('obs', with_targets(rig, list(items), age_ms))
        rig.tick()
        return self.core.inputs[-1].seen

    def test_skull_is_the_only_hostile(self):
        (mark,) = self.seen_for(**dict(SKULL, enemy_yaw=3.0, enemy_pitch=1.0))
        self.assertEqual((mark.yaw, mark.pitch, mark.src, mark.hostile, mark.box), (3.0, 1.0, 'marker', True, None))

    def test_skull_on_a_box_aims_at_the_box(self):
        seen = self.seen_for([detection(2.0, 6.0), detection(30.0, 0.0, box=(0.85, 0.4, 0.95, 0.8))],
                             **dict(SKULL, enemy_x=0.5, enemy_y=0.3))
        self.assertEqual([(s.src, s.hostile, s.yaw, s.pitch) for s in seen],
                         [('marker', True, 2.0, 6.0), ('det', False, 30.0, 0.0)])
        self.assertEqual(seen[0].box, (0.45, 0.4, 0.55, 0.8))

    def test_skull_outside_the_box_zone_stays_on_the_skull(self):
        seen = self.seen_for([detection(2.0, 6.0)], **dict(SKULL, enemy_x=0.5, enemy_y=0.1))
        self.assertEqual([(s.src, s.yaw) for s in seen], [('marker', 0.0), ('det', 2.0)])

    def test_stale_targets_are_ignored(self):
        self.assertEqual(self.seen_for([detection(2.0, 0.0)], age_ms=251), ())
        self.assertEqual([s.src for s in self.seen_for([detection(2.0, 0.0)], age_ms=250)], ['det'])

    def test_occluded_marker_is_a_turn_only_target(self):
        (mark,) = self.seen_for(enemy_cover=True, enemy_cover_yaw=-40.0)
        self.assertEqual((mark.yaw, mark.pitch, mark.src, mark.hostile), (-40.0, None, 'occluded', False))

    def test_yaw_and_pitch_at_frame_use_the_lag(self):
        rig = self.started()
        self.core.cmd = threat.Command(dyaw_deg=10.0, dpitch_deg=4.0)
        rig.observe()
        rig.tick()                                                       # 이 틱 시각 T에 돈다
        self.core.cmd = threat.Command()
        rig.observe(50)                                                  # T+50 프레임: lag 60이라 아직 돌기 전 화면
        rig.tick()
        inp = self.core.inputs[-1]
        self.assertEqual((inp.yaw_now, inp.yaw_at_frame, inp.pitch_now, inp.pitch_at_frame), (10.0, 0.0, 4.0, 0.0))
        rig.observe(50)                                                  # T+100 프레임: 돈 뒤 화면
        rig.tick()
        inp = self.core.inputs[-1]
        self.assertEqual((inp.yaw_at_frame, inp.pitch_at_frame), (10.0, 4.0))

    def test_new_frame_red_streak_depth_and_blocked(self):
        rig = self.started(reticle_state='red')
        rig.observe(reticle_state='red')
        rig.red(4)
        rig.bb.set('blocked', True)
        rig.bb.set('view', {'t_ns': rig.now()})
        rig.bb.set('side_open_left', 0.2)
        rig.bb.set('side_open_right', 0.7)
        rig.tick()
        inp = self.core.inputs[-1]
        self.assertEqual((inp.new_frame, inp.red_streak, inp.reticle, inp.blocked, inp.side_open),
                         (True, 4, 'red', True, (0.2, 0.7)))
        rig.tick()                                                       # 같은 관측
        self.assertFalse(self.core.inputs[-1].new_frame)


# ---------------------------------------------------------------- 출력·halt

class OutputTest(StubBase):
    def test_look_sends_units_clamps_pitch_and_absorbs_refunds(self):
        rig = self.started()
        self.assertEqual(rig.bb.get('combat_pitch_owner'), id(rig.leaf))
        self.core.cmd = threat.Command(dyaw_deg=10.0, dpitch_deg=30.0)
        rig.observe()
        (move,) = moves(rig.tick()[1])
        self.assertEqual((move.dx, move.dy, move.tag), (100, 200, 'look'))  # 세로는 ±20도
        self.assertEqual(rig.bb.get('combat_pitch_sent'), [200])
        rig.bb.set('combat_pitch_refund', -200)                            # 입력 프로세스가 거절했다
        self.core.cmd = threat.Command()
        rig.observe()
        rig.tick()
        self.assertEqual(rig.bb.get('combat_pitch_refund'), 0)
        self.assertEqual(self.core.inputs[-1].pitch_now, 0.0)
        self.assertEqual(moves(rig.halt()), [])                            # 되돌릴 것이 없다

    def test_input_rest_stops_pitch_only(self):
        rig = self.started()
        rig.bb.set('input_rest', True)
        self.core.cmd = threat.Command(dyaw_deg=10.0, dpitch_deg=5.0)
        rig.observe()
        (move,) = moves(rig.tick()[1])
        self.assertEqual((move.dx, move.dy), (100, 0))
        self.assertTrue(self.core.inputs[-1].rest)

    def test_carried_pitch_is_taken_over_and_undone_at_halt(self):
        rig = Rig()
        rig.bb.set('combat_engage', {'pitch_pending_units': 50})
        rig.observe(0)
        rig.begin()
        self.assertEqual(rig.bb.get('combat_engage')['pitch_pending_units'], 0)
        rig.observe()
        rig.tick()
        self.assertEqual(self.core.inputs[-1].pitch_now, 5.0)
        rig.observe()
        self.assertEqual([(i.dx, i.dy) for i in moves(rig.halt())], [(0, -50)])
        self.assertEqual(rig.bb.get('combat_engage')['pitch_pending_units'], 0)

    def test_halt_releases_everything_and_undoes_pitch(self):
        rig = self.started(reticle_state='red')
        self.core.cmd = threat.Command(dpitch_deg=4.0, strafe='left', trigger='hold')
        rig.observe(reticle_state='red')
        rig.red(2)
        rig.tick()
        rig.observe(reticle_state='red', combat=False)
        sent = rig.halt()
        self.assertEqual(keys(sent, 'a', 'd', FIRE), [('release', 'a'), ('release', FIRE)])
        self.assertEqual([i.dy for i in moves(sent)], [-40])
        self.assertIsNone(rig.bb.get('combat_pitch_owner'))
        self.assertFalse(rig.bb.get('threat_ctrl')['running'])
        end = rig.kinds('ctrl_end')[0]
        self.assertEqual((end['reason'], end['shots'], end['tracks'], end['drops']), ('combat_off', 1, 3, 1))
        self.assertEqual(rig.halt(), [])                                   # 두 번 halt해도 아무것도 안 보낸다

    def test_halt_outside_gameplay_hands_pitch_over(self):
        rig = self.started()
        self.core.cmd = threat.Command(dpitch_deg=4.0)
        rig.observe()
        rig.tick()
        rig.bb.set('belief', Belief('menu', 'menu', 0, 1, 1.0))
        self.assertEqual(moves(rig.halt()), [])
        self.assertEqual(rig.bb.get('combat_engage')['pitch_pending_units'], 40)

    def test_preempted_halt_reason(self):
        rig = self.started()
        rig.observe()
        rig.tick()
        rig.halt()
        self.assertEqual(rig.kinds('ctrl_end')[0]['reason'], 'preempted')
        self.assertEqual(rig.kinds('ctrl_start'), [{'policy': 'fight'}])

    def test_strafe_leases_and_never_holds_both(self):
        rig = self.started()
        self.core.cmd = threat.Command(strafe='left')
        rig.observe()
        self.assertEqual([(i.kind, i.key, i.ms, i.tag) for i in rig.tick()[1]], [('hold', 'a', 300, 'ctrl')])
        rig.observe()
        self.assertEqual(keys(rig.tick()[1], 'a', 'd'), [('hold', 'a')])
        self.core.cmd = threat.Command(strafe='right')
        rig.observe()
        self.assertEqual(keys(rig.tick()[1], 'a', 'd'), [('release', 'a'), ('hold', 'd')])
        self.assertEqual(rig.bb.get('threat_ctrl')['strafe'], 'right')
        self.core.cmd = threat.Command()
        rig.observe()
        self.assertEqual(keys(rig.tick()[1], 'a', 'd'), [('release', 'd')])

    def test_no_strafe_clause_means_no_strafe(self):
        spec = {k: v for k, v in THREAT.items() if k != 'strafe'}
        rig = self.started(FakeCard(threat_spec=spec))
        self.core.cmd = threat.Command(strafe='left')
        rig.observe()
        self.assertEqual(rig.tick()[1], [])

    def test_crouched_stands_once_before_the_first_strafe(self):
        rig = self.started(on_card(crouch=True))
        rig.bb.set('crouched', True)
        self.core.cmd = threat.Command(strafe='left')
        rig.observe()
        self.assertEqual(keys(rig.tick()[1], 'c', 'a'), [('tap', 'c'), ('hold', 'a')])
        rig.bb.set('crouched', True)
        rig.observe(500)
        self.assertEqual(keys(rig.tick()[1], 'c', 'a'), [('hold', 'a')])

    def test_refused_input_keeps_running_and_rests(self):
        for kind, cmd, sig in (('move', threat.Command(dyaw_deg=10.0), {}),
                               ('hold', threat.Command(strafe='left'), {}),
                               ('tap', threat.Command(trigger='tap'), dict(SKULL, reticle_state='unknown'))):
            with self.subTest(kind=kind):
                rig = self.started(**sig)
                self.core.cmd = cmd
                rig.refuse = {kind}
                rig.observe(**sig)
                self.assertEqual(rig.tick()[0], R)
                self.assertEqual(rig.bb.get('threat_ctrl')['shots'], 0)
                rig.refuse = set()
                self.core.cmd = threat.Command(dyaw_deg=10.0, strafe='left', trigger='tap')
                rig.observe(**sig)
                status, sent = rig.tick()
                self.assertEqual(status, R)
                self.assertEqual([i for i in sent if i.kind != 'release'], [])
                self.assertTrue(self.core.inputs[-1].rest)
                rig.observe(600, **sig)
                self.assertTrue(rig.tick()[1])


# ---------------------------------------------------------------- 실제 코어·BT

class RealCoreTest(Base):
    """진짜 코어와 진짜 BT 가드로 돈다."""

    def tree(self):
        registry = Registry()
        register_threat_leaves(registry)
        return load_tree(guard('mission_threat', cond('threat_active'), timeout(60_000, act('threat_control'))), registry)

    def test_guard_runs_and_halts_with_the_condition(self):
        rig, tree = Rig(), self.tree()
        rig.observe(0, **SKULL)
        self.assertEqual(tree.tick(rig.ctx()), R)
        rig.observe(**SKULL)
        self.assertEqual(tree.tick(rig.ctx()), R)
        rig.observe(combat=False)
        self.assertEqual(tree.tick(rig.ctx()), F)
        self.assertEqual(rig.kinds('ctrl_end')[0]['reason'], 'combat_off')
        self.assertIsNone(rig.bb.get('combat_pitch_owner'))

    def test_card_without_clause_sends_nothing(self):
        rig, tree = Rig(FakeCard()), self.tree()
        rig.observe(0, **SKULL)
        self.assertEqual(tree.tick(rig.ctx()), F)
        self.assertEqual(rig.all_sent, [])

    def test_aligned_skull_fires_and_turns_nothing_without_evidence(self):
        rig, tree = Rig(), self.tree()
        for _ in range(10):
            rig.observe(reticle_state='unknown', **SKULL)
            tree.tick(rig.ctx())
        shots = fire_intents(rig.all_sent)
        self.assertTrue(shots)
        self.assertTrue(all(i.kind == 'tap' for i in shots))

    def test_chevron_after_a_recent_hit_is_aimed_and_tapped(self):
        rig, tree = Rig(), self.tree()
        for _ in range(60):
            rig.observe(**CHEVRON)
            rig.bb.set('chevron_track', {'frame_id': rig.frame, 'n': 3, 'x': 0.5, 'y': 0.45})
            rig.bb.set('hit_ns', rig.now())
            tree.tick(rig.ctx())
        shots = fire_intents(rig.all_sent)
        self.assertGreater(len(shots), 5)                      # 3초(unconfirmed_ms) 뒤에도 놓지 않는다
        self.assertTrue(all(i.kind == 'tap' for i in shots))
        self.assertGreater(shots and rig.bb.get('combat_fire_ns'), T0_MS * MS + 4000 * MS)

    def test_detector_or_chevron_without_a_hit_never_fire(self):
        rig, tree = Rig(), self.tree()
        for _ in range(30):
            sig = {'reticle_state': 'unknown', 'enemy_seen': False, 'target_seen': True, 'hp': 100, 'enemy_chevron': True,
                   'enemy_chevron_yaw': 0.0, 'enemy_chevron_pitch': 0.0, 'enemy_chevron_x': 0.5, 'enemy_chevron_y': 0.45}
            rig.observe(**sig)
            rig.bb.set('chevron_track', {'frame_id': rig.frame, 'n': 3, 'x': 0.5, 'y': 0.45})
            rig.bb.set('obs', with_targets(rig, [detection(0.0, 0.0)]))
            tree.tick(rig.ctx())
        self.assertEqual(fire_intents(rig.all_sent), [])


class BoxShiftTest(unittest.TestCase):
    def test_box_moves_with_the_camera_turn_into_the_current_frame(self):
        box = (0.4, 0.3, 0.6, 0.7)
        self.assertEqual(_shift_box(box, 0.0, 0.0, 80.0), box)
        moved = _shift_box(box, 20.0, 0.0, 80.0)                 # 탐지 때보다 몸이 왼쪽: 대상은 지금 화면에서 오른쪽
        self.assertGreater(moved[0], box[0])
        self.assertGreater(moved[2], box[2])
        self.assertEqual((moved[1], moved[3]), (box[1], box[3]))
        self.assertIsNone(_shift_box(box, 100.0, 0.0, 80.0))

    def test_unlinked_detections_are_skipped(self):
        obs = Observation(10 * MS, 1, "play", 1.0, {})
        items = [{"yaw_deg": 1.0, "pitch_deg": 0.0, "score": 0.9, "link": []},
                 {"yaw_deg": 2.0, "pitch_deg": 0.0, "score": 0.8, "link": ["marker"]},
                 {"yaw_deg": 3.0, "pitch_deg": 0.0, "score": 0.7}]
        _, out = _detections({"targets": {"t_ns": 10 * MS, "items": items}}, obs, 250.0)
        self.assertEqual([d[0] for d in out], [2.0, 3.0])


if __name__ == '__main__':
    unittest.main()
