"""mission_skill 시험(A3): 전투 스킬(mouse_middle 가젯, ctrl 회피, q 특수 동작)의 공통 문, 깊이 거리 두 번 읽기, 스킬별 문, 대기 시간, 우선순위,
카드 검증, 트리 가지, Agent 전체 루프와 입력 감시기. 카드·입력·사건 전달은 가짜이고 깊이 값은 블랙보드에 직접 쓴다.
시험: python -m unittest agent.tests.test_mission_skill"""
import copy
import json
import unittest
from unittest import mock

from agent.bt.registry import Registry
from agent.contracts import CARD_KEYS, EVENT_DATA, EVENT_KINDS
from agent.perception.registry import flatten
from agent.runtime.mission_skill import combat_skill, combat_skill_enabled, register_combat_skill_leaves, skill_clause
from agent.runtime.mission_trees import mission_library
from agent.spikes.input_watchdog import SKILL_COOLDOWN_NS, Watch
from agent.tests.test_combat_card import combat_card
from agent.tests.test_mission_combat import GAMES, MISSING, MS, F
from agent.tests.test_mission_crouch import CROUCH
from agent.tests.test_mission_relocate import LCard
from agent.tests.test_mission_retreat import RetreatRig
from agent.tests.test_mission_wiring import build_agent
from agent.world.gamecard import SKILL_DEFAULTS, SKILL_KEYS, GameCard, validate_card

CARD = GAMES / 'cyberpunk2077' / 'gamecard.json'
SKILL = {name: {'key': SKILL_KEYS[name], **SKILL_DEFAULTS[name]} for name in SKILL_KEYS}
GADGET_TAP = ('tap', 'mouse_middle', 'combat_skill')
SPECIAL_TAP = ('tap', 'q', 'combat_skill')
DODGE_BACK = [('hold', 's', 'combat_skill'), ('tap', 'ctrl', 'combat_skill')]
OK = {                                                      # 스킬마다 성공하는 (깊이, 신호, 보내는 의도)
    'dodge': (dict(band='near', dist=3.0), {}, DODGE_BACK),
    'special': (dict(band='near', dist=3.0), {}, [SPECIAL_TAP]),
    'gadget': (dict(band='mid', dist=15.0), {'gadget_ready': True}, [GADGET_TAP]),
}


class SCard(LCard):
    """mission.skill이 있는 카드. skill을 주면 그 절만 쓴다."""

    def __init__(self, skill=None, **kw) -> None:
        kw.setdefault('relocate', False)
        super().__init__(**kw)
        if self._mission is not None:
            self._mission['skill'] = copy.deepcopy(SKILL if skill is None else skill)
        self._controls['back'] = {'key': 's'}


def only(name: str, **change) -> SCard:
    return SCard(skill={name: dict(SKILL[name], **change)})


class SkillRig(RetreatRig):
    def __init__(self, card=None) -> None:
        super().__init__(card or SCard())
        self.down: set = set()                              # actuator.held가 주는 눌린 키

    def held(self, now_ns):
        return set(self.down)

    def now(self) -> int:
        return int(self.t_ms * MS)

    def depth(self, band='near', dist=3.0, left=None, right=None) -> None:
        """지금 시각의 새 깊이 읽기."""
        self.bb.update({'view': {'t_ns': self.now()}, 'threat_dist_band': band, 'threat_dist_m': dist,
                        'side_open_left': left, 'side_open_right': right})

    def look(self, dt_ms=200, band='near', dist=3.0, left=None, right=None, **sig) -> None:
        """새 관측과 새 깊이 읽기. 해골은 정면에 보인다."""
        self.observe(dt_ms, **sig)
        self.depth(band, dist, left, right)

    def run(self) -> list:
        self.sent.clear()
        assert combat_skill(self.make_ctx()) is F           # 늘 FAILURE(뒤 가지를 끊지 않는다)
        return [(i.kind, i.key, i.tag) for i in self.sent]

    def step(self, dt_ms=200, **kw) -> list:
        self.look(dt_ms, **kw)
        return self.run()

    def twice(self, **kw) -> list:
        """서로 다른 읽기 두 번. 첫 읽기에서는 아무것도 보내지 않는다."""
        assert self.step(**kw) == []
        return self.step(**kw)

    def hit(self) -> None:
        self.bb.set('hit_ns', self.now())


def attempt(name: str, sig=None, depth=None, before=None, card=None) -> SkillRig:
    """name만 켠 카드에서 성공하는 상황을 만들고 sig·depth·before로 바꿔 두 번 읽힌다."""
    base_depth, base_sig, _ = OK[name]
    rig = SkillRig(card or only(name))
    rig.bb.set('hit_ns', 0)
    for _ in range(2):
        rig.look(**{**base_depth, **(depth or {}), **base_sig, **(sig or {})})
        if before is not None:
            before(rig)
        rig.run()
    return rig


def intents(rig) -> list:
    return [(i.kind, i.key, i.tag) for i in rig.all_sent]


class ClauseTest(unittest.TestCase):
    def test_off_without_the_clause_or_the_combat_section(self):
        for mission in (None, {}, {'combat': {}}, {'skill': SKILL}, {'combat': {}, 'skill': None}, {'combat': {}, 'skill': {}},
                        {'combat': {}, 'skill': 'q'}):
            with self.subTest(mission=mission):
                self.assertIsNone(skill_clause(mission))

    def test_each_sub_clause_is_separate_and_a_wrong_key_turns_it_off(self):
        got = skill_clause({'combat': {}, 'skill': {'gadget': {'key': 'mouse_right'}, 'dodge': {'key': 'ctrl'}, 'special': 'q'}})
        self.assertEqual(got, {'dodge': SKILL['dodge']})
        self.assertIsNone(skill_clause({'combat': {}, 'skill': {'special': {'key': 'e'}, 'dodge': {}}}))

    def test_missing_or_wrong_values_take_the_defaults(self):
        bad = {name: {'key': key, **{field: 'x' for field in SKILL_DEFAULTS[name]}} for name, key in SKILL_KEYS.items()}
        self.assertEqual(skill_clause({'combat': {}, 'skill': bad}), SKILL)
        got = skill_clause({'combat': {}, 'skill': {'gadget': {'key': 'mouse_middle', 'dist_m': [25, 8], 'tap_ms': 99_999},
                                                    'dodge': {'key': 'ctrl', 'move_ms': 5, 'hit_ms': 500}}})
        self.assertEqual(got['gadget'], SKILL['gadget'])
        self.assertEqual(got['dodge'], dict(SKILL['dodge'], hit_ms=500))

    def test_the_cooldown_never_goes_below_the_default_which_is_above_the_watchdog_limit(self):
        short = {name: {'key': key, 'cooldown_ms': 100} for name, key in SKILL_KEYS.items()}
        got = skill_clause({'combat': {}, 'skill': short})
        for name, key in SKILL_KEYS.items():
            self.assertEqual(got[name]['cooldown_ms'], SKILL_DEFAULTS[name]['cooldown_ms'])
            self.assertGreater(got[name]['cooldown_ms'] * MS, SKILL_COOLDOWN_NS[key])
        longer = skill_clause({'combat': {}, 'skill': {'special': {'key': 'q', 'cooldown_ms': 60_000}}})
        self.assertEqual(longer['special']['cooldown_ms'], 60_000)

    def test_events_and_card_keys_are_registered(self):
        for kind, keys in (('gadget_throw', 'dist_m, yaw, pitch'), ('dodge', 'dir, hit_ms, side_l, side_r, dist_m'),
                           ('special_q', 'band, dist_m, yaw, pitch')):
            with self.subTest(kind=kind):
                self.assertIn(kind, EVENT_KINDS)             # 등록되지 않은 사건은 타임라인이 버린다
                self.assertEqual(EVENT_DATA[kind], keys)
        self.assertIn('mission.skill', CARD_KEYS)

    def test_without_the_clause_nothing_happens(self):
        card = SCard()
        del card._mission['skill']
        rig = SkillRig(card)
        rig.hit()
        self.assertEqual(rig.twice(gadget_ready=True), [])
        self.assertFalse(combat_skill_enabled(rig.make_ctx()))
        self.assertIsNone(rig.bb.get('combat_skill'))


class SuccessTest(unittest.TestCase):
    def test_special_taps_q(self):
        rig = SkillRig(only('special'))
        self.assertEqual(rig.twice(), [SPECIAL_TAP])
        self.assertEqual(rig.sent[0].ms, 80)
        self.assertEqual(rig.events, [('bt', 'special_q', {'band': 'near', 'dist_m': 3.0, 'yaw': 0.0, 'pitch': 0.0})])

    def test_gadget_taps_the_middle_button(self):
        rig = SkillRig(only('gadget'))
        self.assertEqual(rig.twice(band='mid', dist=15.0, gadget_ready=True), [GADGET_TAP])
        self.assertEqual(rig.sent[0].ms, 80)
        self.assertEqual(rig.events, [('bt', 'gadget_throw', {'dist_m': 15.0, 'yaw': 0.0, 'pitch': 0.0})])

    def test_dodge_holds_a_direction_and_taps_ctrl(self):
        rig = SkillRig(only('dodge'))
        rig.hit()                                           # 0 ms 피격
        self.assertEqual(rig.twice(), DODGE_BACK)
        self.assertEqual([i.ms for i in rig.sent], [250, 80])
        self.assertEqual(rig.events, [('bt', 'dodge', {'dir': 'back', 'hit_ms': 400, 'side_l': None, 'side_r': None,
                                                       'dist_m': 3.0})])

    def test_dodge_goes_to_the_open_side_only_with_a_clear_difference_else_back(self):
        for left, right, name, key in ((0.7, 0.2, 'left', 'a'), (0.2, 0.7, 'right', 'd'), (0.7, 0.5, 'left', 'a'),
                                       (0.5, 0.7, 'right', 'd'), (0.5, 0.69, 'back', 's'), (0.5, 0.5, 'back', 's'),
                                       (None, 0.9, 'back', 's'), (0.9, None, 'back', 's'), (None, None, 'back', 's')):
            with self.subTest(left=left, right=right):
                rig = SkillRig(only('dodge'))
                rig.hit()
                self.assertEqual(rig.twice(left=left, right=right)[0], ('hold', key, 'combat_skill'))
                self.assertEqual(rig.events[-1][2]['dir'], name)

    def test_dodge_with_the_direction_key_already_down_never_releases_it(self):
        rig = SkillRig(only('dodge'))
        rig.hit()
        rig.down = {'s'}
        self.assertEqual(rig.twice(), DODGE_BACK)
        self.assertFalse(any(i.kind == 'release' for i in rig.all_sent))

    def test_dodge_without_the_direction_control_does_nothing(self):
        card = only('dodge')
        del card._controls['back']
        rig = SkillRig(card)
        rig.hit()
        self.assertEqual(rig.twice(), [])
        self.assertEqual(rig.bb.get('combat_skill')['last'], {})


class CommonGateTest(unittest.TestCase):
    def test_the_base_situations_succeed(self):
        for name, (_, _, want) in OK.items():
            with self.subTest(name):
                self.assertEqual(intents(attempt(name)), want)

    def test_every_gate_closes_every_skill(self):
        cases = {
            'combat_off': dict(sig={'combat': False}),
            'combat_truthy': dict(sig={'combat': 1}),
            'menu': dict(before=lambda r: r.set_class('menu')),
            'dialog': dict(sig={'state': 'dialog'}, before=lambda r: r.set_class('dialog')),
            'dying': dict(sig={'state': 'dying'}, before=lambda r: r.set_class('dead')),
            'forbidden': dict(before=lambda r: r.bb.set('forbidden', True)),
            'hp_zero': dict(sig={'hp': 0}),
            'hp_dead': dict(before=lambda r: r.bb.set('hp_dead', True)),
            'stale_frame': dict(before=lambda r: r.bb.set('frame_age_ms', 500)),
            'unknown_frame_age': dict(before=lambda r: r.bb.set('frame_age_ms', None)),
            'in_vehicle': dict(sig={'in_vehicle': True}),
            'weapon_holstered': dict(sig={'weapon_drawn': False}),
            'band_unknown': dict(depth={'band': None, 'dist': None}),
            'no_view': dict(before=lambda r: r.bb.set('view', None)),
            'stale_view': dict(before=lambda r: r.bb.set('view', {'t_ns': r.now() - 1100 * MS})),
        }
        for name in OK:
            for case, kw in cases.items():
                with self.subTest(skill=name, case=case):
                    self.assertEqual(intents(attempt(name, **kw)), [])

    def test_unknown_vehicle_and_weapon_signals_do_not_close(self):
        for sig in ({'in_vehicle': None}, {'in_vehicle': False}, {'weapon_drawn': None}, {'weapon_drawn': True}):
            for name, (_, _, want) in OK.items():
                with self.subTest(skill=name, sig=sig):
                    self.assertEqual(intents(attempt(name, sig=sig)), want)

    def test_nothing_without_threat_cues(self):
        for name in OK:
            with self.subTest(name), mock.patch('agent.perception.depth.threat_cues', None):
                self.assertEqual(intents(attempt(name)), [])

    def test_nothing_without_the_combat_perception(self):
        for kw in ({'enemy_marker': False}, {'combat_hud': False}):
            with self.subTest(kw=kw):
                self.assertEqual(intents(attempt('special', card=SCard(skill={'special': SKILL['special']}, **kw))), [])


class DepthReadTest(unittest.TestCase):
    def test_one_read_is_not_enough(self):
        rig = SkillRig(only('special'))
        self.assertEqual(rig.step(band='mid', dist=20.0), [])
        self.assertEqual(rig.step(), [])                    # near 한 번
        self.assertEqual(rig.step(), [SPECIAL_TAP])

    def test_the_same_read_seen_on_two_ticks_counts_once(self):
        rig = SkillRig(only('special'))
        rig.look()
        self.assertEqual(rig.run(), [])
        self.assertEqual(rig.run(), [])
        rig.observe(100)                                    # 새 관측, 같은 깊이 읽기
        self.assertEqual(rig.run(), [])
        self.assertEqual(rig.step(100), [SPECIAL_TAP])

    def test_an_unknown_read_breaks_the_chain(self):
        rig = SkillRig(only('special'))
        self.assertEqual(rig.step(), [])
        self.assertEqual(rig.step(band=None, dist=None), [])
        self.assertEqual(rig.step(), [])
        self.assertEqual(rig.step(), [SPECIAL_TAP])

    def test_reads_too_far_apart_are_not_consecutive(self):
        rig = SkillRig(only('special'))
        self.assertEqual(rig.step(), [])
        self.assertEqual(rig.step(1100), [])
        self.assertEqual(rig.step(), [SPECIAL_TAP])


class DodgeGateTest(unittest.TestCase):
    def test_needs_a_recent_hit(self):
        for hit_ns, want in ((None, []), (400 * MS - 2001 * MS, []), (401 * MS, []), (400 * MS - 2000 * MS, DODGE_BACK)):
            with self.subTest(hit_ns=hit_ns):
                rig = SkillRig(only('dodge'))
                rig.bb.set('hit_ns', hit_ns)                # 두 번째 읽기는 400 ms
                self.assertEqual(rig.twice(), want)

    def test_needs_near(self):
        for band, dist in (('mid', 6.0), ('far', 30.0)):
            with self.subTest(band=band):
                self.assertEqual(intents(attempt('dodge', depth={'band': band, 'dist': dist})), [])


class DodgeMoveTest(unittest.TestCase):
    """자리 옮기기·물러나기·돌파가 도는 중이거나 지금 시작할 수 있으면 회피 키(방향·ctrl)가 하나도 나가지 않고 대기 시간도 쓰지 않는다."""

    def assert_blocked(self, rig, **kw) -> None:
        self.assertEqual(rig.step(**kw), [])
        self.assertEqual(intents(rig), [])
        self.assertEqual(rig.bb.get('combat_skill')['last'], {})

    def test_not_while_a_move_is_running(self):
        for key in ('combat_relocate', 'combat_retreat', 'combat_breakaway'):
            with self.subTest(key):
                rig = SkillRig(only('dodge'))
                rig.bb.set(key, {'episode': 0, 'running': True})
                rig.hit()
                self.assert_blocked(rig)
                self.assert_blocked(rig)
                rig.bb.set(key, None)
                rig.hit()
                self.assertEqual(rig.step(), DODGE_BACK)

    def test_not_when_relocate_can_start(self):
        rig = SkillRig(SCard(skill={'dodge': SKILL['dodge']}, relocate=True))
        rig.look(3000)                                      # 진척 없이 stall_ms: relocate_ready
        rig.hit()
        self.assertEqual(rig.run(), [])
        self.assert_blocked(rig)
        rig.bb.set('combat_relocate', {'episode': 0, 'n': 1, 'strafes': 1, 'running': False, 'last_end_ns': rig.now()})
        rig.hit()
        self.assertEqual(rig.step(), DODGE_BACK)

    def test_not_when_retreat_can_start(self):
        rig = SkillRig(only('dodge'))
        rig.hit()
        self.assert_blocked(rig, enemy_seen=False)
        self.assert_blocked(rig, enemy_seen=False)          # 두 번째 읽기: 거리 조건은 찼다
        rig.bb.set('combat_retreat', {'episode': 0, 'retreats': 3, 'running': False})      # 물러나기를 다 썼다
        rig.hit()
        self.assertEqual(rig.step(enemy_seen=False), DODGE_BACK)

    def test_not_when_breakaway_can_start(self):
        card = only('dodge')
        card._mission['retreat']['breakaway'] = {'run_ms': 3000}
        rig = SkillRig(card)
        route = {'route_visible': True, 'route_bearing': 0.0}
        rig.bb.set('breakaway', {'objective_deaths': 1})
        rig.bb.set('objective_dist', {'stable_m': 10, 'stable_t_ns': 0})
        rig.hit()
        self.assert_blocked(rig, **route)
        self.assert_blocked(rig, **route)
        rig.bb.set('objective_dist', None)
        rig.hit()
        self.assertEqual(rig.step(**route), DODGE_BACK)

    def test_special_and_gadget_still_run_while_moving(self):
        rig = SkillRig()
        rig.bb.set('combat_relocate', {'episode': 0, 'running': True})
        rig.hit()
        self.assertEqual(rig.twice(gadget_ready=True), [SPECIAL_TAP])
        self.assertEqual(rig.step(band='mid', dist=9.0, gadget_ready=True), [])
        self.assertEqual(rig.step(band='mid', dist=9.0, gadget_ready=True), [GADGET_TAP])


class DodgeCrouchTest(unittest.TestCase):
    """웅크린 상태(자세 믿음 bb.crouched나 지금 신호 stance)에서는 회피 키(방향·ctrl)가 하나도 나가지 않고 대기 시간도 쓰지 않는다."""

    def test_not_while_crouched_and_at_once_after_standing(self):
        cases = (('belief', True, {}, {}),
                 ('signal', None, {'stance': 'crouch'}, {'stance': 'stand'}),
                 ('signal_over_belief', False, {'stance': 'crouch'}, {'stance': None}))
        for name, crouched, low, up in cases:
            with self.subTest(name):
                rig = SkillRig(only('dodge'))
                rig.bb.set('crouched', crouched)
                rig.hit()
                self.assertEqual(rig.twice(**low), [])
                self.assertEqual(rig.step(**low), [])
                self.assertEqual(intents(rig), [])
                self.assertEqual(rig.bb.get('combat_skill')['last'], {})
                rig.bb.set('crouched', False)
                rig.hit()
                self.assertEqual(rig.step(**up), DODGE_BACK)

    def test_special_and_gadget_still_run_while_crouched(self):
        rig = SkillRig()
        rig.bb.set('crouched', True)
        rig.hit()
        low = {'gadget_ready': True, 'stance': 'crouch'}
        self.assertEqual(rig.twice(**low), [SPECIAL_TAP])
        self.assertEqual(rig.step(band='mid', dist=9.0, **low), [])
        self.assertEqual(rig.step(band='mid', dist=9.0, **low), [GADGET_TAP])


class SpecialGateTest(unittest.TestCase):
    def test_near_or_within_near_m(self):
        for band, dist, want in (('mid', 9.0, [SPECIAL_TAP]), ('mid', 10.0, [SPECIAL_TAP]), ('near', None, [SPECIAL_TAP]),
                                 ('mid', 10.1, []), ('mid', None, []), ('far', 5.0, [])):
            with self.subTest(band=band, dist=dist):
                self.assertEqual(intents(attempt('special', depth={'band': band, 'dist': dist})), want)

    def test_either_form_may_fill_each_read(self):
        rig = SkillRig(only('special'))
        self.assertEqual(rig.step(), [])
        self.assertEqual(rig.step(band='mid', dist=9.0), [SPECIAL_TAP])

    def test_the_target_must_be_aligned(self):
        chevron = {'enemy_seen': False, 'enemy_chevron': True, 'enemy_chevron_yaw': 5.0, 'enemy_chevron_pitch': -5.0}
        cases = (({'enemy_yaw': 10.0, 'enemy_pitch': -10.0}, [SPECIAL_TAP]), ({'enemy_yaw': 10.1}, []), ({'enemy_pitch': -10.1}, []),
                 ({'enemy_seen': False}, []), (chevron, [SPECIAL_TAP]), (dict(chevron, enemy_chevron_yaw=11.0), []),
                 (dict(chevron, enemy_chevron_pitch=MISSING), []),
                 (dict(chevron, enemy_seen=True, enemy_yaw=11.0), []))          # 해골이 있으면 갈매기표를 보지 않는다
        for sig, want in cases:
            with self.subTest(sig=sig):
                self.assertEqual(intents(attempt('special', sig=sig)), want)

    def test_a_cyan_reticle_blocks(self):
        for state, want in (('cyan', []), ('red', [SPECIAL_TAP]), ('unknown', [SPECIAL_TAP])):
            with self.subTest(state=state):
                self.assertEqual(intents(attempt('special', sig={'reticle_state': state})), want)


class GadgetGateTest(unittest.TestCase):
    def test_needs_gadget_ready(self):
        for ready in (None, False, 1, MISSING):
            with self.subTest(ready=ready):
                self.assertEqual(intents(attempt('gadget', sig={'gadget_ready': ready})), [])

    def test_the_mid_band_and_distance_range(self):
        for band, dist, want in (('mid', 8.0, [GADGET_TAP]), ('mid', 25.0, [GADGET_TAP]), ('mid', None, []),
                                 ('mid', 7.9, []), ('mid', 25.1, []), ('near', 4.0, []), ('near', 15.0, []), ('far', 25.0, [])):
            with self.subTest(band=band, dist=dist):
                self.assertEqual(intents(attempt('gadget', depth={'band': band, 'dist': dist})), want)

    def test_never_when_either_read_has_no_distance(self):
        for first, second in ((None, 15.0), (15.0, None)):
            with self.subTest(first=first, second=second):
                rig = SkillRig(only('gadget'))
                for dist in (first, second):
                    self.assertEqual(rig.step(band='mid', dist=dist, gadget_ready=True), [])

    def test_never_when_either_read_is_near(self):
        for first, second in (('near', 'mid'), ('mid', 'near')):
            with self.subTest(first=first, second=second):
                rig = SkillRig(only('gadget'))
                for band in (first, second):
                    self.assertEqual(rig.step(band=band, dist=4.0 if band == 'near' else 15.0, gadget_ready=True), [])

    def test_the_target_and_the_reticle(self):
        for sig in ({'reticle_state': 'cyan'}, {'enemy_yaw': 10.1}, {'enemy_seen': False}):
            with self.subTest(sig=sig):
                self.assertEqual(intents(attempt('gadget', sig=sig)), [])


class CooldownTest(unittest.TestCase):
    def ready_again(self, rig, name) -> list:
        depth, sig, _ = OK[name]
        rig.hit()
        return rig.step(**depth, **sig)

    def test_each_skill_waits_its_cooldown_across_combats(self):
        for name, (_, _, want) in OK.items():
            with self.subTest(name):
                cooldown = SKILL_DEFAULTS[name]['cooldown_ms']
                rig = attempt(name)                          # 400 ms에 썼다
                self.assertEqual(intents(rig), want)
                rig.bb.set('combat_since_ns', rig.now())     # 새 전투여도 대기는 이어진다
                rig.advance(cooldown - 600)
                self.assertEqual(self.ready_again(rig, name), [])        # 읽기 한 번
                self.assertEqual(self.ready_again(rig, name), [])        # 대기 200 ms 남음
                self.assertEqual(self.ready_again(rig, name), want)

    def test_a_refused_tap_still_waits_and_emits_nothing(self):
        rig = SkillRig(only('special'))
        rig.refuse = {'tap'}
        self.assertEqual(rig.twice(), [SPECIAL_TAP])
        self.assertEqual(rig.events, [])
        rig.refuse = set()
        self.assertEqual(rig.step(), [])

    def test_a_refused_direction_hold_sends_no_ctrl_and_still_waits(self):
        rig = SkillRig(only('dodge'))
        rig.refuse = {'hold'}
        rig.hit()
        self.assertEqual(rig.twice(), DODGE_BACK[:1])
        self.assertEqual(rig.events, [])
        rig.refuse = set()
        self.assertEqual(rig.step(), [])

    def test_a_key_that_is_still_down_is_not_sent_and_not_recorded(self):
        for name in OK:
            with self.subTest(name):
                rig = attempt(name, before=lambda r, key=SKILL_KEYS[name]: r.down.add(key))
                self.assertEqual(intents(rig), [])
                self.assertEqual(rig.bb.get('combat_skill')['last'], {})


class PriorityTest(unittest.TestCase):
    def test_one_per_tick_dodge_then_special_then_gadget(self):
        rig = SkillRig()
        rig.hit()
        self.assertEqual(rig.twice(gadget_ready=True), DODGE_BACK)
        self.assertEqual(rig.step(gadget_ready=True), [SPECIAL_TAP])
        self.assertEqual(rig.step(gadget_ready=True), [])                    # near면 가젯은 던지지 않는다
        self.assertEqual(rig.step(band='mid', dist=9.0, gadget_ready=True), [])      # 앞 읽기가 near
        self.assertEqual(rig.step(band='mid', dist=9.0, gadget_ready=True), [GADGET_TAP])

    def test_special_wins_over_gadget(self):
        rig = SkillRig()
        self.assertEqual(rig.twice(band='mid', dist=9.0, gadget_ready=True), [SPECIAL_TAP])
        self.assertEqual(rig.step(band='mid', dist=9.0, gadget_ready=True), [GADGET_TAP])


class CardValidationTest(unittest.TestCase):
    @staticmethod
    def skill_card(skill) -> dict:
        data = combat_card()
        data['perception']['skill'] = {'rect': [0.1, 0.9, 0.2, 0.98]}
        data['controls'].update(left={'key': 'a'}, right={'key': 'd'}, back={'key': 's'})
        data['mission']['skill'] = copy.deepcopy(skill)
        return data

    def assert_problem(self, data, text):
        problems = validate_card(data)
        self.assertTrue(any(text in p for p in problems), f'{text!r} not in {problems}')

    def test_a_full_and_an_empty_clause_pass(self):
        for skill in (SKILL, {}, {'dodge': {'key': 'ctrl'}}):
            with self.subTest(skill=skill):
                self.assertEqual(validate_card(self.skill_card(skill)), [])
        self.assertEqual(GameCard.from_dict(self.skill_card(SKILL)).mission()['skill'], SKILL)

    def test_bad_values(self):
        cases = ((3, 'mission.skill: 객체가 아님'), ({'gadget': 3}, 'mission.skill.gadget: 객체여야 함'),
                 ({'gadget': {}}, 'skill.gadget.key'), ({'dodge': {'key': 'shift'}}, 'skill.dodge.key'),
                 ({'special': {'key': 'e'}}, 'skill.special.key'),
                 ({'dodge': {'key': 'ctrl', 'tap_ms': 10}}, 'skill.dodge.tap_ms'),
                 ({'dodge': {'key': 'ctrl', 'move_ms': 'x'}}, 'skill.dodge.move_ms'),
                 ({'dodge': {'key': 'ctrl', 'hit_ms': 0}}, 'skill.dodge.hit_ms'),
                 ({'dodge': {'key': 'ctrl', 'cooldown_ms': 3000}}, 'skill.dodge.cooldown_ms'),
                 ({'special': {'key': 'q', 'cooldown_ms': 20000}}, 'skill.special.cooldown_ms'),
                 ({'gadget': {'key': 'mouse_middle', 'cooldown_ms': 30000}}, 'skill.gadget.cooldown_ms'),
                 ({'special': {'key': 'q', 'near_m': True}}, 'skill.special.near_m'),
                 ({'special': {'key': 'q', 'align_deg': -1}}, 'skill.special.align_deg'),
                 ({'gadget': {'key': 'mouse_middle', 'dist_m': [25, 8]}}, 'skill.gadget.dist_m'),
                 ({'gadget': {'key': 'mouse_middle', 'dist_m': [0, 8]}}, 'skill.gadget.dist_m'),
                 ({'gadget': {'key': 'mouse_middle', 'dist_m': 8}}, 'skill.gadget.dist_m'))
        for skill, text in cases:
            with self.subTest(skill=skill):
                self.assert_problem(self.skill_card(skill), text)
                with self.assertRaises(ValueError):
                    GameCard.from_dict(self.skill_card(skill))

    def test_requirements(self):
        data = self.skill_card(SKILL)
        del data['mission']['combat']
        self.assert_problem(data, 'mission.skill: mission.combat')
        data = self.skill_card(SKILL)
        del data['perception']['skill']
        self.assert_problem(data, 'mission.skill.gadget: perception.skill')
        data = self.skill_card(SKILL)
        del data['controls']['back']
        self.assert_problem(data, 'mission.skill.dodge: controls.back.key')


class TreeTest(unittest.TestCase):
    @staticmethod
    def names(card) -> list:
        return [c.get('name') for c in mission_library(card)['task_mission']['children']]

    def test_registration(self):
        registry = Registry()
        register_combat_skill_leaves(registry)
        self.assertIsNotNone(registry.get_condition('combat_skill_enabled'))
        self.assertTrue(registry.get_action('combat_skill').instant)

    def test_branch_position(self):
        card = SCard()
        names = self.names(card)
        i = names.index('mission_skill')
        self.assertEqual((names[i - 1], names[i + 1]), ('mission_draw', 'mission_combat'))
        card._mission['crouch'] = dict(CROUCH)
        names = self.names(card)
        i = names.index('mission_skill')
        self.assertEqual((names[i - 1], names[i + 1]), ('mission_combat_posture', 'mission_combat'))
        self.assertEqual(self.names(SCard(retreat=False))[:3], ['mission_pitch', 'mission_skill', 'mission_combat'])
        del card._mission['skill']
        self.assertEqual(self.names(card), [n for n in names if n != 'mission_skill'])

    def test_the_cyberpunk_card(self):
        card = GameCard.load(CARD)
        expected = copy.deepcopy(SKILL)
        expected['gadget']['align_deg'] = 6
        expected['special']['align_deg'] = 5
        self.assertEqual(skill_clause(card.mission()), expected)
        data = flatten(json.loads(CARD.read_text(encoding='utf-8')))[0]
        self.assertEqual(validate_card(data), [])
        for note in (data['mission']['skill']['note'], data['perception']['skill']['note']):
            self.assertIn('이 절을 지우면', note)
            self.assertIn('실게임 미측정', note)
        used = {c['key'] for c in data['controls'].values() if isinstance(c, dict) and 'key' in c}
        self.assertFalse(used & set(SKILL_KEYS.values()))            # 키는 controls(SLM 행동 목록)에 두지 않는다
        names = self.names(card)
        i = names.index('mission_skill')
        self.assertEqual((names[i - 1], names[i + 1]), ('mission_combat_posture', 'mission_heal'))
        del data['mission']['skill']
        self.assertEqual(self.names(GameCard.from_dict(data)), [n for n in names if n != 'mission_skill'])


class AgentLoopTest(unittest.TestCase):
    """Agent.tick 전체로 돈다(사이버펑크 카드). 전투 중 정면 해골, 깊이는 near이고 틱마다 새 피격이 있다. 스킬 의도와 전투·믿음 사건을
    입력 감시기에 넣는다."""

    def run_agent(self, combat, ticks=100):
        def fake(image):
            return {'combat': combat, 'enemy_seen': True, 'enemy_count': 1, 'enemy_yaw': 0.0, 'enemy_pitch': 0.0,
                    'reticle_state': 'unknown', 'in_vehicle': None, 'weapon_drawn': None, 'route_visible': True, 'route_bearing': 0.0,
                    'marker_seen': True, 'marker_bearing': 0.0, 'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.4}
        dog, violations, skills, events = Watch(), [], [], []

        def emit(src, kind, data):
            events.append(kind)
            skill = kind == 'intent' and data.get('key') in SKILL_COOLDOWN_NS
            if skill:
                skills.append(data['key'])
            if skill or kind in ('combat_start', 'combat_end', 'belief_change'):
                why = dog.feed({'t_ns': clock(), 'kind': kind, 'data': dict(data)})
                if why:
                    violations.append(why)

        agent = build_agent('cyberpunk2077', extra_signals=[fake], emit=emit)
        game, clock = agent.source, agent.clock
        for _ in range(ticks):
            agent.bb.update({'view': {'t_ns': clock(), 'strips': [0.5] * 16, 'grid': [[0.2] * 16 for _ in range(9)],
                                      'hfov_deg': 107.5},
                             'threat_dist_band': 'near', 'threat_dist_m': 3.0, 'hit_ns': clock()})
            agent.tick()
            clock.advance(100)
            game.step()
        return skills, violations, events

    def test_skills_run_in_combat_within_the_watchdog_rules(self):
        skills, violations, events = self.run_agent(True)
        self.assertEqual(skills.count('q'), 1)
        self.assertGreaterEqual(skills.count('ctrl'), 1)          # 뒤의 회피는 자리 옮기기가 시작할 수 있으면 막힌다
        self.assertEqual(skills.count('mouse_middle'), 0)          # near
        self.assertEqual(violations, [])
        self.assertIn('dodge', events)
        self.assertIn('special_q', events)

    def test_nothing_out_of_combat(self):
        skills, _, _ = self.run_agent(False, ticks=40)
        self.assertEqual(skills, [])


if __name__ == '__main__':
    unittest.main()
