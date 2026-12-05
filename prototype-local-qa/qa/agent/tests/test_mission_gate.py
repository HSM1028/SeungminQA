"""mission_gate 시험(12-06 Head U12): 입력 안전 문. 상호작용 안내 F와 발사를 위험한 때에 보내지 않는다.
62차 217.6초: 글자 없는 F 안내가 오토바이에 태웠고, 219.9초부터 조준선 'unknown'인 채 갈매기표 117발이 나갔다.
카드·입력·사건 전달은 가짜고 MissionMonitor는 진짜다.
시험: python -m unittest agent.tests.test_mission_gate"""
import json
import unittest

from agent.contracts import CARD_KEYS, EVENT_DATA, EVENT_KINDS, Observation
from agent.runtime.mission_combat import EngageChevron, reticle_red_ready
from agent.runtime.mission_gate import BB_KEY, DEFAULTS, fire_block, gate_clause, cue_block, prompt_block, trigger_block
from agent.runtime.mission_monitor import MissionMonitor
from agent.runtime.mission_retreat import draw_weapon, weapon_draw_pending
from agent.tests.test_combat_card import ENEMY_XH, combat_card
from agent.tests.test_mission_combat import CHEV, FIRE, MISSING, MS, F, R, S, fire_intents
from agent.tests.test_mission_firehold import CARD, HOLD, HOLD_I, REL, TAP, HoldRig, desc, hold_card
from agent.tests.test_mission_leaves import REG, FakeCard, Harness, cond, ns
from agent.world.gamecard import GameCard, validate_card

GATE = {'after_combat_ms': 10000, 'threat_ms': 2000, 'confirm': 2, 'stale_ms': 5000, 'unknown_rest_ms': 3000}
TRIGGER = {'vehicle': ({'in_vehicle': True}, 'in_vehicle'), 'holstered': ({'weapon_drawn': False}, 'holstered')}
OPEN = ({}, {'in_vehicle': None, 'weapon_drawn': None}, {'in_vehicle': False, 'weapon_drawn': True})
PROMPT = {'prompt': {'roi': 'prompt', 'control': 'advance', 'min_chars': 3, 'fresh_ms': 1500, 'retry_ms': 1500, 'tries': 2,
                     'block_ms': 60000, 'cue_m': 50}}
LEAVES = ('press_prompt', 'press_prompt_cue')
F_BLOCKS = ('combat', 'after_combat', 'skull', 'chevron', 'diamond', 'vehicle')
MARK = {'skull': 'enemy_seen', 'chevron': 'enemy_chevron', 'diamond': 'enemy_cover'}


def gate_card(fire_hold=HOLD, gate=GATE, retreat=False):
    card = hold_card(fire_hold)
    if gate is not None:
        card._mission['safety_gate'] = dict(gate)
    if retreat:
        card._mission['retreat'] = {'hold_max_ms': 45000}
    return card


def gate_events(rig) -> list:
    return [d for s, k, d in rig.events if k == 'safety_gate']


# ---------------------------------------------------------------- 발사

def engage_run(fire_hold, ticks=20, reticle='red', **sig) -> HoldRig:
    """정면 해골에 교전 잎을 돌린다(누름 감시도 매 틱)."""
    rig = HoldRig(gate_card(fire_hold))
    rig.see(0, reticle, **sig)
    rig.see(100, reticle, **sig)
    rig.begin()
    for _ in range(ticks):
        rig.see(100, reticle, **sig)
        rig.guard()
        rig.act()
    return rig


def chevron_run(fire_hold, ticks=20, reticle='red', gate=GATE, **sig) -> tuple:
    """고립 갈매기표 교전. (rig, 발사 시각 ms 목록)."""
    rig = HoldRig(gate_card(fire_hold, gate))
    rig.leaf = EngageChevron()
    shots = []

    def look(dt_ms):
        rig.see(dt_ms, reticle, **{**CHEV, **sig})
        rig.bb.set('chevron_track', {'frame_id': rig.frame, 'n': 2, 'x': 0.52, 'y': 0.4})
        rig.bb.set('hit_ns', int(rig.t_ms * MS))

    look(0)
    look(100)
    rig.begin()
    for _ in range(ticks):
        look(100)
        rig.guard()
        if fire_intents(rig.tick()[1]):
            shots.append(rig.t_ms)
    return rig, shots


def reticle_run(fire_hold, ticks=20, **sig) -> HoldRig:
    """해골 없이 조준선 빨강 발사를 돌린다."""
    rig = HoldRig(gate_card(fire_hold))
    rig.see(0, enemy_seen=False, **sig)
    for _ in range(ticks):
        rig.see(100, enemy_seen=False, **sig)
        rig.guard()
        rig.red()
    return rig


class TriggerBlockTest(unittest.TestCase):
    def runs(self, fire_hold, **sig):
        yield 'engage', engage_run(fire_hold, **sig)
        yield 'chevron', chevron_run(fire_hold, **sig)[0]
        yield 'reticle_red', reticle_run(fire_hold, **sig)

    def test_no_fire_input_on_a_vehicle_or_with_the_weapon_holstered(self):
        for name, (sig, _) in TRIGGER.items():
            for fire_hold in (None, HOLD):
                for path, rig in self.runs(fire_hold, **sig):
                    with self.subTest(name=name, hold=fire_hold is not None, path=path):
                        self.assertEqual(fire_intents(rig.all_sent), [])
                        self.assertEqual(rig.violations, [])

    def test_fire_goes_out_when_the_readings_do_not_block(self):
        for sig in OPEN:
            for fire_hold in (None, HOLD):
                for path, rig in self.runs(fire_hold, **sig):
                    with self.subTest(sig=sig, hold=fire_hold is not None, path=path):
                        self.assertTrue(fire_intents(rig.all_sent))

    def test_reticle_red_condition_is_false_while_blocked(self):
        for name, (sig, reason) in TRIGGER.items():
            with self.subTest(name):
                rig = reticle_run(None, ticks=1, **sig)
                self.assertEqual(trigger_block(rig.make_ctx()), reason)
                self.assertFalse(reticle_red_ready(rig.make_ctx()))
                self.assertEqual(rig.red(), (F, []))

    def test_the_engagement_keeps_aiming_while_blocked(self):
        rig = engage_run(None, ticks=2, in_vehicle=True)
        rig.see(enemy_yaw=10.0, in_vehicle=True)
        status, sent = rig.tick()
        self.assertEqual((status, [i.kind for i in sent]), (R, ['move']))

    def test_an_active_hold_is_released_with_the_reason(self):
        for start in ('start_reticle', 'start_engage'):
            for name, (sig, reason) in TRIGGER.items():
                with self.subTest(start=start, name=name):
                    rig = getattr(HoldRig(gate_card()), start)()
                    extra = {'enemy_seen': False} if start == 'start_reticle' else {}
                    rig.see(**extra, **sig)
                    self.assertEqual(rig.guard(), [])                 # 읽기 한 번은 확정이 아니다
                    rig.see(**extra, **sig)
                    self.assertEqual(rig.guard(), [REL])
                    self.assertEqual(rig.reasons(), [{'ms': 200, 'reason': reason}])
                    self.assertEqual(rig.violations, [])


class DrawTapTest(unittest.TestCase):
    def rig(self, reticle='red', **sig) -> HoldRig:
        rig = HoldRig(gate_card(retreat=True))
        rig.see(0, reticle, enemy_seen=False, **sig)
        rig.see(100, reticle, enemy_seen=False, **sig)
        rig.sent.clear()
        return rig

    def test_not_drawn_on_a_vehicle_and_drawn_after_leaving_it(self):
        rig = self.rig(in_vehicle=True)
        self.assertEqual(draw_weapon(rig.make_ctx()), F)
        self.assertEqual(desc(rig.sent), [])
        for _ in range(2):
            rig.see(enemy_seen=False, in_vehicle=False)
        rig.sent.clear()
        self.assertEqual(draw_weapon(rig.make_ctx()), S)
        self.assertEqual(desc(rig.sent), [('tap', FIRE, 80, 'draw')])

    def test_a_weapon_that_stays_holstered_is_drawn_again_a_few_times(self):
        rig = self.rig(weapon_drawn=False)
        rig.bb.set('combat_since_ns', int(rig.t_ms * MS))
        taps = []
        for _ in range(120):
            rig.see(100, enemy_seen=False, weapon_drawn=False)
            rig.sent.clear()
            if weapon_draw_pending(rig.make_ctx()):
                self.assertEqual(draw_weapon(rig.make_ctx()), S)
                taps.append(rig.t_ms)
        self.assertEqual(len(taps), 3)
        self.assertTrue(all(b - a >= 2000 for a, b in zip(taps, taps[1:])))

    def test_a_drawn_weapon_is_not_drawn_again(self):
        rig = self.rig(weapon_drawn=True)
        self.assertEqual(draw_weapon(rig.make_ctx()), S)
        for _ in range(40):
            rig.see(100, enemy_seen=False, weapon_drawn=True)
            self.assertFalse(weapon_draw_pending(rig.make_ctx()))

    def test_drawn_when_holstered_or_the_reticle_rests(self):
        rig = self.rig(weapon_drawn=False)
        self.assertEqual(draw_weapon(rig.make_ctx()), S)
        self.assertEqual(desc(rig.sent), [('tap', FIRE, 80, 'draw')])
        rig = self.rig('unknown')
        rig.see(4000, 'unknown', enemy_seen=False)
        self.assertEqual(fire_block(rig.make_ctx()), 'reticle_unknown')
        rig.sent.clear()
        self.assertEqual(draw_weapon(rig.make_ctx()), S)


class UnknownRestTest(unittest.TestCase):
    def test_engage_rests_after_3_s_of_unknown_and_resumes_on_red(self):
        for fire_hold in (None, HOLD):
            with self.subTest(hold=fire_hold is not None):
                rig = HoldRig(gate_card(fire_hold))
                rig.see(0, 'unknown')
                rig.begin()
                shots = []
                for _ in range(55):
                    rig.see(100, 'unknown')
                    rig.guard()
                    if fire_intents(rig.tick()[1]):
                        shots.append(rig.t_ms)
                self.assertTrue(shots)
                self.assertGreater(max(shots), 2500)
                self.assertLessEqual(max(shots), 3000)
                rig.see(100, 'red')
                self.assertIsNone(fire_block(rig.make_ctx()))
                self.assertEqual(rig.act()[1], [TAP])                 # 빨강 한 관측은 단발 탭

    def test_chevron_engage_stops_after_3_s_of_unknown(self):
        for fire_hold in (None, HOLD):
            with self.subTest(hold=fire_hold is not None):
                rig, shots = chevron_run(fire_hold, ticks=55, reticle='unknown')
                self.assertTrue(shots)
                self.assertLessEqual(max(shots), 3000)

    def test_without_the_clause_or_the_signal_it_keeps_firing(self):
        for label, kw in (('no clause', {'reticle': 'unknown', 'gate': None}), ('no signal', {'reticle': MISSING})):
            with self.subTest(label):
                rig, shots = chevron_run(None, ticks=55, **kw)
                self.assertGreater(max(shots), 5000)

    def test_red_cyan_or_combat_off_reset_the_run(self):
        for label, reticle, sig in (('red', 'red', {}), ('cyan', 'cyan', {}), ('combat off', 'unknown', {'combat': False})):
            with self.subTest(label):
                rig = HoldRig(gate_card())
                rig.see(0, 'unknown')
                rig.see(3000, 'unknown')
                self.assertIsNone(fire_block(rig.make_ctx()))         # 3000 ms 정각은 아직 쏜다
                rig.see(1, 'unknown')
                self.assertEqual(fire_block(rig.make_ctx()), 'reticle_unknown')
                rig.see(100, reticle, **sig)
                self.assertIsNone(fire_block(rig.make_ctx()))
                rig.see(100, 'unknown')
                rig.see(3000, 'unknown')
                self.assertIsNone(fire_block(rig.make_ctx()))
                rig.see(1, 'unknown')
                self.assertEqual(fire_block(rig.make_ctx()), 'reticle_unknown')


class ConfirmTest(unittest.TestCase):
    def feed(self, rig, *reads, name='in_vehicle', dt_ms=100) -> None:
        for read in reads:
            rig.see(dt_ms, **{name: read})

    def value(self, rig):
        return trigger_block(rig.make_ctx())

    def test_two_new_observations_in_a_row_confirm(self):
        for reads in ((True,), (True, None, True), (True, MISSING, True), (True, False, True), (1, 1), ('True', 'True')):
            with self.subTest(reads=reads):
                rig = HoldRig(gate_card())
                self.feed(rig, *reads)
                self.assertIsNone(self.value(rig))
        rig = HoldRig(gate_card())
        self.feed(rig, True, True)
        self.assertEqual(self.value(rig), 'in_vehicle')

    def test_the_same_frame_counts_once(self):
        rig = HoldRig(gate_card())
        self.feed(rig, True)
        for _ in range(5):
            rig.advance(100)
            rig.mon.update(rig.bb.snapshot(), int(rig.t_ms * MS), rig.bb)
        self.assertIsNone(self.value(rig))

    def test_the_value_holds_until_two_other_reads(self):
        rig = HoldRig(gate_card())
        self.feed(rig, True, True, False, None, False, MISSING)
        self.assertEqual(self.value(rig), 'in_vehicle')
        self.feed(rig, False, False)
        self.assertIsNone(self.value(rig))
        self.assertIs(rig.bb.get(BB_KEY)['in_vehicle'], False)

    def test_a_confirmed_value_expires_without_a_supporting_read(self):
        for name, read, reason in (('in_vehicle', True, 'in_vehicle'), ('weapon_drawn', False, 'holstered')):
            with self.subTest(name):
                rig = HoldRig(gate_card())
                self.feed(rig, read, read, name=name)
                self.feed(rig, None, name=name, dt_ms=5000)
                self.assertEqual(self.value(rig), reason)
                self.feed(rig, None, name=name, dt_ms=1)
                self.assertIsNone(self.value(rig))
                self.assertIsNone(rig.bb.get(BB_KEY)[name])
                self.feed(rig, read, name=name)
                self.assertIsNone(self.value(rig))                    # 버린 뒤에는 다시 두 번

    def test_expiry_also_applies_between_monitor_updates(self):
        rig = HoldRig(gate_card())
        self.feed(rig, True, True)
        rig.advance(5001)
        self.assertIsNone(self.value(rig))

    def test_a_single_agreeing_read_refreshes(self):
        rig = HoldRig(gate_card())
        self.feed(rig, True, True)
        self.feed(rig, None, True, None, dt_ms=2000)               # 마지막 None은 확정 뒤 6000 ms, 받쳐 준 True 뒤 2000 ms
        self.assertEqual(self.value(rig), 'in_vehicle')


class EventTest(unittest.TestCase):
    def test_one_event_per_change_not_per_tick(self):
        rig = HoldRig(gate_card())
        for _ in range(10):
            rig.see(in_vehicle=True)
        self.assertEqual(gate_events(rig), [
            {'prompt': 'combat', 'fire': '', 'cue': 'combat', 'in_vehicle': None, 'weapon_drawn': None},
            {'prompt': 'in_vehicle', 'fire': 'in_vehicle', 'cue': 'in_vehicle', 'in_vehicle': True, 'weapon_drawn': None}])

    def test_registered(self):
        self.assertIn('safety_gate', EVENT_KINDS)                     # 등록되지 않은 사건은 타임라인이 버린다
        self.assertEqual(EVENT_DATA['safety_gate'], 'prompt, fire, cue, in_vehicle, weapon_drawn')
        self.assertIn('mission.safety_gate', CARD_KEYS)


# ---------------------------------------------------------------- 안내 F

class PromptCard(FakeCard):
    def combat_hud(self):
        return {'checks': []}


class PromptRig(Harness):
    def __init__(self, gate=GATE) -> None:
        mission = dict(PROMPT) if gate is None else dict(PROMPT, safety_gate=dict(gate))
        super().__init__(PromptCard(mission))
        self.frame = 0
        self.mon = MissionMonitor(self.services['card'], lambda src, kind, data: self.events.append((src, kind, dict(data))))

    def obs(self, t_ms, **signals) -> None:
        """모니터를 거치지 않은 관측과 안내 글자·목표 거리."""
        self.frame += 1
        self.bb.set('obs', Observation(ns(t_ms), self.frame, 'play', 1.0, {'combat': False, 'prompt_cue': True, **signals}))
        self.bb.set('objective_dist', {'stable_m': 10})
        self.put_text('Press F to open', t_ms)

    def look(self, t_ms, **signals) -> None:
        self.obs(t_ms, **signals)
        self.mon.update(self.bb.snapshot(), ns(t_ms), self.bb)

    def block(self, name, t_ms) -> None:
        """t_ms-100과 t_ms의 두 관측으로 t_ms에 name 이유가 서게 한다."""
        if name == 'combat':
            first = second = {'combat': True}
        elif name == 'after_combat':
            first, second = {'combat': True}, {}
        elif name == 'vehicle':
            first = second = {'in_vehicle': True}
        elif name == 'diamond':
            first = second = {MARK[name]: True}                       # 마름모는 두 관측 잇따라야 친다
        else:
            first, second = {MARK[name]: True}, {}                    # 깜박인 표시: 앞 관측에만 있다
        self.look(t_ms - 100, **first)
        self.look(t_ms, **second)

    def leaf(self, name, t_ms):
        leaf = REG.get_action(name).impl()
        leaf.start(self.ctx(t_ms))
        return leaf


class PromptBlockTest(unittest.TestCase):
    def test_nothing_blocks_the_conditions_and_both_presses(self):
        for sig in OPEN:
            with self.subTest(sig=sig):
                for name in LEAVES:
                    rig = PromptRig()
                    rig.look(900, **sig)
                    rig.look(1000, **sig)
                    self.assertTrue(cond(rig, 'prompt_usable', 1000))
                    self.assertTrue(cond(rig, 'prompt_cue_near', 1000))
                    leaf = rig.leaf(name, 1000)
                    rig.look(1100, **sig)
                    self.assertEqual(leaf.tick(rig.ctx(1100)), R)
                    rig.look(2700, **sig)
                    self.assertEqual(leaf.tick(rig.ctx(2700)), R)
                    self.assertEqual(rig.act.kinds(), [('tap', 'f'), ('tap', 'f')])

    def test_each_block_closes_the_conditions_and_the_first_press(self):
        for block in F_BLOCKS:
            for name in LEAVES:
                with self.subTest(block=block, leaf=name):
                    rig = PromptRig()
                    leaf = rig.leaf(name, 1000)
                    rig.block(block, 1100)
                    self.assertFalse(cond(rig, 'prompt_usable', 1100))
                    self.assertFalse(cond(rig, 'prompt_cue_near', 1100))
                    self.assertEqual(leaf.tick(rig.ctx(1100)), F)
                    self.assertEqual(rig.act.intents, [])

    def test_each_block_stops_the_retry(self):
        for block in F_BLOCKS:
            for name in LEAVES:
                with self.subTest(block=block, leaf=name):
                    rig = PromptRig()
                    leaf = rig.leaf(name, 1000)
                    rig.look(1100)
                    self.assertEqual(leaf.tick(rig.ctx(1100)), R)
                    rig.block(block, 2700)
                    self.assertEqual(leaf.tick(rig.ctx(2700)), F)
                    self.assertEqual(rig.act.kinds(), [('tap', 'f')])

    def test_windows(self):
        rig = PromptRig()
        rig.look(900, combat=True)
        rig.look(1000)
        rig.obs(11000)
        self.assertEqual(prompt_block(rig.ctx(11000)), 'after_combat')
        self.assertIsNone(prompt_block(rig.ctx(11001)))
        for mark in MARK.values():
            with self.subTest(mark):
                rig = PromptRig()
                rig.look(900, **{mark: True})
                rig.look(1000, **{mark: True})
                rig.obs(3000)
                self.assertEqual(prompt_block(rig.ctx(3000)), 'threat')
                self.assertIsNone(prompt_block(rig.ctx(3001)))

    def test_the_current_observation_blocks_before_the_monitor_sees_it(self):
        for sig in ({'combat': True}, {'enemy_seen': True}, {'enemy_chevron': True}):
            with self.subTest(sig=sig):
                rig = PromptRig()
                rig.look(1000)
                rig.obs(1100, **sig)
                self.assertFalse(cond(rig, 'prompt_usable', 1100))
                self.assertFalse(cond(rig, 'prompt_cue_near', 1100))

    def test_a_single_diamond_read_does_not_block(self):
        rig = PromptRig()
        rig.look(1000)
        rig.look(1100, enemy_cover=True)
        self.assertIsNone(prompt_block(rig.ctx(1100)))
        rig.look(1200)
        rig.look(1300, enemy_cover=True)
        self.assertIsNone(prompt_block(rig.ctx(1300)))

    def test_holstered_does_not_block_the_prompt(self):
        rig = PromptRig()
        rig.look(900, weapon_drawn=False)
        rig.look(1000, weapon_drawn=False)
        self.assertTrue(cond(rig, 'prompt_usable', 1000))

    def test_without_the_clause_the_old_behaviour(self):
        for block in ('after_combat', 'skull', 'chevron', 'diamond', 'vehicle'):
            for name in LEAVES:
                with self.subTest(block=block, leaf=name):
                    rig = PromptRig(None)
                    leaf = rig.leaf(name, 1000)
                    rig.block(block, 1100)
                    self.assertTrue(cond(rig, 'prompt_usable', 1100))
                    self.assertTrue(cond(rig, 'prompt_cue_near', 1100))
                    self.assertEqual(leaf.tick(rig.ctx(1100)), R)
                    self.assertEqual(rig.act.kinds(), [('tap', 'f')])
                    self.assertIsNone(rig.bb.get(BB_KEY))
                    self.assertEqual(rig.kinds('safety_gate'), [])

    def test_without_the_clause_fire_ignores_the_readings(self):
        rig = HoldRig(gate_card(None, None, retreat=True))
        for _ in range(3):
            rig.see(in_vehicle=True, weapon_drawn=False)
        self.assertIsNone(fire_block(rig.make_ctx()))
        rig.sent.clear()
        self.assertEqual(draw_weapon(rig.make_ctx()), S)
        rig.advance(300)
        rig.begin()
        rig.see(in_vehicle=True, weapon_drawn=False)
        self.assertEqual(rig.act()[1], [TAP])
        self.assertEqual(gate_events(rig), [])


# ---------------------------------------------------------------- 카드

class HostileAreaTest(unittest.TestCase):
    def run_leaf(self, name, hostile):
        rig = PromptRig()
        rig.look(900, area_hostile=hostile)
        rig.look(1000, area_hostile=hostile)
        leaf = rig.leaf(name, 1000)
        rig.look(1100, area_hostile=hostile)
        leaf.tick(rig.ctx(1100))
        return rig

    def test_hostile_area_blocks_only_the_textless_cue(self):
        rig = self.run_leaf('press_prompt_cue', True)
        self.assertEqual(rig.act.intents, [])
        self.assertFalse(cond(rig, 'prompt_cue_near', 1100))
        self.assertTrue(cond(rig, 'prompt_usable', 1100))
        self.assertIsNone(prompt_block(rig.ctx(1100)))
        self.assertEqual(cue_block(rig.ctx(1100)), 'area_hostile')
        self.assertEqual(rig.events[-1][2]['cue'], 'area_hostile')
        self.assertEqual(self.run_leaf('press_prompt', True).act.kinds(), [('tap', 'f')])

    def test_unread_or_clear_area_keeps_the_old_behaviour(self):
        for hostile in (None, False, 1):
            for name in LEAVES:
                with self.subTest(hostile=hostile, leaf=name):
                    self.assertEqual(self.run_leaf(name, hostile).act.kinds(), [('tap', 'f')])

    def test_hostile_stops_the_cue_retry(self):
        rig = PromptRig()
        leaf = rig.leaf('press_prompt_cue', 1000)
        rig.look(1100)
        self.assertEqual(leaf.tick(rig.ctx(1100)), R)
        rig.look(2700, area_hostile=True)
        self.assertEqual(leaf.tick(rig.ctx(2700)), F)
        self.assertEqual(rig.act.kinds(), [('tap', 'f')])

    def test_without_the_gate_clause_nothing_changes(self):
        rig = PromptRig(None)
        rig.look(1000, area_hostile=True)
        self.assertTrue(cond(rig, 'prompt_cue_near', 1000))
        self.assertIsNone(cue_block(rig.ctx(1000)))


class CardTest(unittest.TestCase):
    def card(self, clause) -> dict:
        data = combat_card({}, ENEMY_XH)
        data['mission']['safety_gate'] = clause
        return data

    def test_clause(self):
        for mission in (None, {}, {'safety_gate': None}, {'safety_gate': 3}):
            with self.subTest(mission=mission):
                self.assertIsNone(gate_clause(mission))
        self.assertEqual(gate_clause({'safety_gate': {}}), DEFAULTS)
        self.assertEqual(gate_clause({'safety_gate': {'threat_ms': 500, 'stale_ms': 0}}), dict(DEFAULTS, threat_ms=500))
        self.assertEqual(DEFAULTS, GATE)

    def test_validation(self):
        for clause in ({}, dict(GATE, note='근거')):
            with self.subTest(clause=clause):
                self.assertEqual(validate_card(self.card(clause)), [])
        self.assertEqual(GameCard.from_dict(self.card({})).mission()['safety_gate'], GATE)
        for clause, text in ((3, 'safety_gate: 객체가 아님'), ({'after_combat_ms': 0}, 'safety_gate.after_combat_ms'),
                             ({'threat_ms': '2000'}, 'safety_gate.threat_ms'), ({'confirm': 1.5}, 'safety_gate.confirm'),
                             ({'stale_ms': -1}, 'safety_gate.stale_ms'), ({'unknown_rest_ms': True}, 'safety_gate.unknown_rest_ms')):
            with self.subTest(clause=clause):
                problems = validate_card(self.card(clause))
                self.assertTrue(any(text in p for p in problems), problems)
        data = self.card({})
        del data['perception']['combat']
        self.assertTrue(any('safety_gate: perception.combat' in p for p in validate_card(data)))

    def test_the_cyberpunk_card(self):
        data = json.loads(CARD.read_text(encoding='utf-8'))
        clause = data['mission']['safety_gate']
        self.assertEqual(gate_clause(data['mission']), GATE)
        self.assertIn('U12', clause['note'])
        self.assertEqual(validate_card(data), [])


if __name__ == '__main__':
    unittest.main()
