"""mission_weapon 잎 시험(12-05 Head U6): 탄약이 비면 1·2·3으로 무기를 바꾸고, 탄창만 비면 r로 재장전한다.
43차: 탄약 000|000에서 발사 163발. U5가 빈총 발사를 막았지만 그 뒤 쏠 수단이 없었다. 카드·입력·사건 전달은 가짜다.
시험: python -m unittest agent.tests.test_mission_weapon"""
import unittest

from agent.runtime.mission_trees import mission_library
from agent.runtime.mission_weapon import reload_ready, switch_weapon, tap_reload, weapon_switch_ready
from agent.tests.test_mission_combat import F, MS
from agent.tests.test_mission_retreat import RCard, RetreatRig

SWITCH = {'keys': ['1', '2', '3'], 'wait_ms': 1500, 'tap_ms': 80}
RELOAD = {'key': 'r', 'gap_ms': 3000, 'tap_ms': 80, 'mag_max': 0}


class WCard(RCard):
    """mission.weapon이 있는 카드. switch·reload는 dict면 그 값, True면 기본 절, False면 없다."""

    def __init__(self, switch=True, reload=True, weapon=True, **kw) -> None:
        super().__init__(**kw)
        if weapon and self._mission is not None:
            clause = {}
            if switch:
                clause['switch'] = dict(SWITCH) if switch is True else switch
            if reload:
                clause['reload'] = dict(RELOAD) if reload is True else reload
            self._mission['weapon'] = clause


class WeaponRig(RetreatRig):
    def __init__(self, card=None) -> None:
        super().__init__(card or WCard())

    def ammo(self, mag=0, reserve=0, t_ms=None, **sig) -> None:
        """관측 하나를 올리고(지금 신호도 같은 탄약) MissionMonitor가 썼을 확정을 흉내 낸다. t_ms는 확정 시각(기본: 지금)."""
        self.observe(0, ammo_mag=mag, ammo_reserve=reserve, **sig)
        self.confirm(mag, reserve, t_ms)

    def confirm(self, mag, reserve, t_ms=None) -> None:
        self.bb.set('ammo_confirmed', {'mag': mag, 'reserve': reserve, 't_ns': int((self.t_ms if t_ms is None else t_ms) * MS)})
        self.bb.set('ammo_empty', mag == 0 and reserve == 0)

    def go(self, dt_ms, mag=0, reserve=0, confirm_new=True, signals=True, **sig) -> None:
        """dt_ms 뒤에 새 관측을 올린다. confirm_new면 새 확정(지금 시각), 아니면 확정은 그대로 둔다. signals가 거짓이면 탄약 신호를 뺀다."""
        extra = {'ammo_mag': mag, 'ammo_reserve': reserve} if signals else {}
        self.observe(dt_ms, **extra, **sig)
        if confirm_new:
            self.confirm(mag, reserve)

    def sw_ready(self) -> bool:
        return weapon_switch_ready(self.make_ctx())

    def rl_ready(self) -> bool:
        return reload_ready(self.make_ctx())

    def switch(self):
        """switch_weapon을 한 번 돌려 (상태, 이번에 보낸 의도)를 준다."""
        self.sent.clear()
        status = switch_weapon(self.make_ctx())
        return status, list(self.sent)

    def reload(self):
        self.sent.clear()
        status = tap_reload(self.make_ctx())
        return status, list(self.sent)


def taps(sent) -> list:
    return [(i.kind, i.key, i.tag) for i in sent]


class SwitchGateTest(unittest.TestCase):
    def test_taps_the_next_slot_when_empty_in_combat(self):
        rig = WeaponRig()
        rig.ammo(0, 0)
        self.assertTrue(rig.sw_ready())
        status, sent = rig.switch()
        self.assertIs(status, F)                                       # 탭을 보내고도 늘 FAILURE(뒤 가지를 끊지 않는다)
        self.assertEqual(taps(sent), [('tap', '2', 'weapon')])         # 지금 슬롯을 모르니 1을 들고 있다고 보고 2부터
        self.assertEqual(sent[0].ms, 80)
        self.assertEqual(rig.kinds('weapon_switch'), [{'from': '1', 'to': '2', 'mag': 0, 'reserve': 0}])
        self.assertEqual(rig.bb.get('combat_weapon'),
                         {'episode': 0, 'slot': '2', 'tries': 1, 'last_ns': int(rig.t_ms * MS)})

    def test_never_taps_without_every_gate(self):
        cases = {
            'not_empty_false': lambda r: r.ammo(0, 5),
            'not_empty_none': lambda r: (r.ammo(0, 0), r.bb.set('ammo_empty', None)),
            'combat_off': lambda r: r.ammo(0, 0, combat=False),
            'combat_truthy_not_true': lambda r: r.ammo(0, 0, combat=1),
            'menu': lambda r: (r.set_class('menu'), r.ammo(0, 0)),
            'dying': lambda r: (r.set_class('dead'), r.ammo(0, 0)),
            'hp_zero_signal': lambda r: r.ammo(0, 0, hp=0),
            'hp_dead_bb': lambda r: (r.ammo(0, 0), r.bb.set('hp_dead', True)),
            'no_episode': lambda r: (r.ammo(0, 0), r.bb.set('combat_since_ns', None)),
        }
        for name, setup in cases.items():
            with self.subTest(name):
                rig = WeaponRig()
                setup(rig)
                self.assertFalse(rig.sw_ready())
                status, sent = rig.switch()
                self.assertIs(status, F)
                self.assertEqual(sent, [])
                self.assertEqual(rig.events, [])
                self.assertIsNone(rig.bb.get('combat_weapon'))

    def test_first_tap_needs_a_fresh_zero_signal_now(self):
        # 리뷰 P2-a: bb.ammo_empty는 HUD가 사라져도 남는다. 지금 프레임 신호가 정수 (0, 0)이고 프레임이 신선할 때만 첫 탭이다
        cases = {
            'signals_none': lambda r: (r.ammo(0, 0), r.observe(100)),
            'mag_none': lambda r: (r.ammo(0, 0), r.observe(100, ammo_reserve=0)),
            'reserve_none': lambda r: (r.ammo(0, 0), r.observe(100, ammo_mag=0)),
            'mag_nonzero': lambda r: (r.ammo(0, 0), r.observe(100, ammo_mag=3, ammo_reserve=0)),
            'reserve_nonzero': lambda r: (r.ammo(0, 0), r.observe(100, ammo_mag=0, ammo_reserve=5)),
            'stale_frame': lambda r: (r.ammo(0, 0), r.bb.set('frame_age_ms', 500)),
            'unknown_age': lambda r: (r.ammo(0, 0), r.bb.set('frame_age_ms', None)),
        }
        for name, setup in cases.items():
            with self.subTest(name):
                rig = WeaponRig()
                setup(rig)
                self.assertIs(rig.bb.get('ammo_empty'), True)           # 확정은 그대로 비었다
                self.assertFalse(rig.sw_ready())
                self.assertEqual(rig.switch()[1], [])
                self.assertIsNone(rig.bb.get('combat_weapon'))
        rig = WeaponRig()
        rig.ammo(0, 0)
        rig.observe(100)                                               # HUD가 보이지 않는 동안은 안 누르고
        self.assertFalse(rig.sw_ready())
        rig.observe(100, ammo_mag=0, ammo_reserve=0)                   # 다시 (0, 0)이 읽히면 누른다
        self.assertTrue(rig.sw_ready())

    def test_dying_state_class_is_not_gameplay(self):
        rig = WeaponRig()
        rig.observe(0, ammo_mag=0, ammo_reserve=0)
        rig.confirm(0, 0)
        rig.observe(0, state='dying', ammo_mag=0, ammo_reserve=0)      # 관측 부류가 dying이면 게임 화면이 아니다(카드 CLASSES: dying -> dead)
        self.assertFalse(rig.sw_ready())

    def test_needs_the_card_clause(self):
        for name, card in (('no_weapon', WCard(weapon=False)), ('no_switch', WCard(switch=False)),
                           ('no_mission', WCard(mission=False))):
            with self.subTest(name):
                rig = WeaponRig(card)
                rig.ammo(0, 0)
                self.assertFalse(rig.sw_ready())
                self.assertEqual(rig.switch()[1], [])


class SwitchCycleTest(unittest.TestCase):
    def test_two_three_one_then_stops_with_a_wait_between(self):
        rig = WeaponRig()
        rig.ammo(0, 0)
        self.assertEqual(taps(rig.switch()[1]), [('tap', '2', 'weapon')])
        rig.go(1000, confirm_new=True)                                 # 1.0초: 새 확정이 있어도 기다린다
        self.assertFalse(rig.sw_ready())
        self.assertEqual(rig.switch()[1], [])
        rig.go(499)                                                    # 1.499초
        self.assertFalse(rig.sw_ready())
        rig.go(1)                                                      # 1.5초: 새 확정 (0, 0)이면 다음 슬롯
        self.assertTrue(rig.sw_ready())
        self.assertEqual(taps(rig.switch()[1]), [('tap', '3', 'weapon')])
        rig.go(1500)
        self.assertEqual(taps(rig.switch()[1]), [('tap', '1', 'weapon')])    # 3 다음은 1
        rig.go(1500)
        self.assertFalse(rig.sw_ready())                               # 세 번 뒤 멈춤
        self.assertEqual(rig.switch()[1], [])
        rig.go(10_000)
        self.assertFalse(rig.sw_ready())
        self.assertEqual([(d['from'], d['to']) for d in rig.kinds('weapon_switch')], [('1', '2'), ('2', '3'), ('3', '1')])
        self.assertEqual(rig.bb.get('combat_weapon')['tries'], 3)
        self.assertEqual({i.key for i in rig.all_sent}, {'2', '3', '1'})     # 1·2·3 말고는 어떤 키도 안 보냈다

    def test_a_new_confirm_that_is_not_empty_stops(self):
        rig = WeaponRig()
        rig.ammo(0, 0)
        rig.switch()
        rig.go(1500, mag=12, reserve=40)                               # 슬롯 2에 탄이 있다: ammo_empty가 False가 된다
        self.assertFalse(rig.sw_ready())
        self.assertEqual(rig.switch()[1], [])

    def test_the_wait_ends_only_with_a_new_empty_read(self):
        rig = WeaponRig()
        rig.ammo(0, 0)
        rig.switch()
        rig.go(2000, confirm_new=False, signals=False)                 # 확정은 낡았고(t_ns <= 바꾸기 시각) 신호도 없다
        rig.bb.set('frame_age_ms', 500)                                # 프레임도 낡았다: 신호가 없다고 HUD 없는 슬롯으로 단정하지 않는다
        self.assertFalse(rig.sw_ready())
        rig.bb.set('frame_age_ms', 0)
        rig.go(100, confirm_new=False, mag=0, reserve=0)               # 신호가 (0, 0): 확정 t_ns는 값이 같아 갱신되지 않아도 새 읽기다
        self.assertTrue(rig.sw_ready())
        rig.go(100, confirm_new=False, mag=3, reserve=0)               # 지금 신호가 (0, 0)이 아니면 새 읽기가 아니다
        self.assertFalse(rig.sw_ready())

    def test_a_stale_frame_does_not_count_as_a_new_read(self):
        rig = WeaponRig()
        rig.ammo(0, 0)
        rig.switch()
        rig.go(2000, confirm_new=False, mag=0, reserve=0)
        rig.bb.set('frame_age_ms', 500)
        self.assertFalse(rig.sw_ready())

    def test_a_slot_without_ammo_hud_is_skipped_to_the_next_slot(self):
        # 리뷰 P2-b: 근접 무기 슬롯이면 탄약 HUD가 없다(신호 None). wait_ms 뒤 신선한 프레임에서 신호가 정수가 아니면 쏠 수 없다고 보고 다음 슬롯
        rig = WeaponRig()
        rig.ammo(0, 0)
        self.assertEqual(taps(rig.switch()[1]), [('tap', '2', 'weapon')])
        rig.go(1499, confirm_new=False, signals=False)                 # 기다리는 중
        self.assertFalse(rig.sw_ready())
        rig.go(1, confirm_new=False, signals=False)                    # 1.5초: 확정은 낡았고 HUD가 없다
        self.assertTrue(rig.sw_ready())
        self.assertEqual(taps(rig.switch()[1]), [('tap', '3', 'weapon')])
        rig.go(1500, confirm_new=False, signals=False)
        self.assertEqual(taps(rig.switch()[1]), [('tap', '1', 'weapon')])
        rig.go(1500, confirm_new=False, signals=False)
        self.assertFalse(rig.sw_ready())                               # 시도 수 상한: 세 번 뒤 멈춤
        self.assertEqual(rig.switch()[1], [])
        self.assertEqual(rig.bb.get('combat_weapon')['tries'], 3)
        self.assertEqual([(d['from'], d['to']) for d in rig.kinds('weapon_switch')], [('1', '2'), ('2', '3'), ('3', '1')])

    def test_one_missing_ammo_signal_also_counts_as_no_hud(self):
        for name, extra in (('mag_none', {'ammo_reserve': 0}), ('reserve_none', {'ammo_mag': 0})):
            with self.subTest(name):
                rig = WeaponRig()
                rig.ammo(0, 0)
                rig.switch()
                rig.go(1500, confirm_new=False, signals=False, **extra)
                self.assertTrue(rig.sw_ready())

    def test_a_slot_with_a_readable_ammo_hud_stops_the_cycle(self):
        # 지금 신호가 정수이고 (0, 0)이 아니면 쏠 수 있는 슬롯이다: 멈춤(새 확정 t_ns가 늦은 (0, 0)이어도)
        for mag, reserve in ((12, 40), (0, 30), (5, 0)):
            with self.subTest(mag=mag, reserve=reserve):
                rig = WeaponRig()
                rig.ammo(0, 0)
                rig.switch()
                rig.go(1500, confirm_new=False, mag=mag, reserve=reserve)
                self.assertFalse(rig.sw_ready())
                self.assertEqual(rig.switch()[1], [])
        rig = WeaponRig()
        rig.ammo(0, 0)
        rig.switch()
        rig.go(1500, confirm_new=True, mag=0, reserve=0)
        rig.observe(0, ammo_mag=7, ammo_reserve=0)                     # 확정은 늦은 (0, 0)인데 지금 신호는 탄이 있다
        self.assertFalse(rig.sw_ready())

    def test_a_new_combat_counts_again(self):
        rig = WeaponRig()
        rig.ammo(0, 0)
        for _ in range(3):
            rig.switch()
            rig.go(1500)
        self.assertFalse(rig.sw_ready())
        rig.bb.set('combat_since_ns', int(rig.t_ms * MS))              # 다음 전투
        rig.go(0)
        self.assertTrue(rig.sw_ready())
        self.assertEqual(taps(rig.switch()[1]), [('tap', '2', 'weapon')])
        self.assertEqual(rig.bb.get('combat_weapon')['tries'], 1)
        self.assertEqual(rig.bb.get('combat_weapon')['episode'], int(rig.t_ms * MS))

    def test_a_refused_tap_still_counts(self):
        rig = WeaponRig()
        rig.ammo(0, 0)
        rig.refuse.add('tap')
        status, sent = rig.switch()
        self.assertIs(status, F)
        self.assertEqual(rig.kinds('weapon_switch'), [])               # 보내지 못했으니 사건이 없다
        self.assertEqual(rig.bb.get('combat_weapon')['tries'], 1)
        self.assertFalse(rig.sw_ready())                               # 되풀이하지 않는다(대기 중)

    def test_card_values_are_used(self):
        rig = WeaponRig(WCard(switch={'keys': ['2', '3'], 'wait_ms': 500, 'tap_ms': 40}))
        rig.ammo(0, 0)
        status, sent = rig.switch()
        self.assertEqual(taps(sent), [('tap', '3', 'weapon')])         # 첫 키(2)를 들고 있다고 본다
        self.assertEqual(sent[0].ms, 40)
        rig.go(499)
        self.assertFalse(rig.sw_ready())
        rig.go(1)
        self.assertEqual(taps(rig.switch()[1]), [('tap', '2', 'weapon')])
        rig.go(500)
        self.assertFalse(rig.sw_ready())                               # 키가 둘이니 두 번이 상한


class ReloadTest(unittest.TestCase):
    def test_taps_r_once_per_confirmation_and_again_for_a_new_one_after_the_gap(self):
        rig = WeaponRig()
        rig.ammo(0, 30)
        self.assertTrue(rig.rl_ready())
        confirmed_t = rig.bb.get('ammo_confirmed')['t_ns']
        status, sent = rig.reload()
        self.assertIs(status, F)
        self.assertEqual(taps(sent), [('tap', 'r', 'reload')])
        self.assertEqual(sent[0].ms, 80)
        self.assertEqual(rig.kinds('reload'), [{'mag': 0, 'reserve': 30}])
        self.assertEqual(rig.bb.get('ammo_reload'), {'last_ns': int(rig.t_ms * MS), 'confirmed_t_ns': confirmed_t})
        for dt in (1000, 1000, 999, 1, 5000):                          # 같은 확정(t_ns 그대로)이면 3초가 지나도 다시 누르지 않는다
            rig.go(dt, mag=0, reserve=30, confirm_new=False)
            self.assertFalse(rig.rl_ready())
            self.assertEqual(rig.reload()[1], [])
        self.assertEqual(len(rig.kinds('reload')), 1)
        rig.go(100, mag=0, reserve=30, confirm_new=True)               # 확정이 새로 바뀌어(t_ns가 다르다) 다시 탄창 0·예비 > 0
        self.assertTrue(rig.rl_ready())
        self.assertEqual(taps(rig.reload()[1]), [('tap', 'r', 'reload')])
        self.assertEqual(len(rig.kinds('reload')), 2)
        self.assertEqual(rig.bb.get('ammo_reload')['confirmed_t_ns'], rig.bb.get('ammo_confirmed')['t_ns'])
        self.assertNotEqual(rig.bb.get('ammo_reload')['confirmed_t_ns'], confirmed_t)

    def test_a_new_confirmation_still_waits_the_gap(self):
        rig = WeaponRig()
        rig.ammo(0, 30)
        rig.reload()
        for dt in (1000, 1000, 999):                                   # 새 확정이 들어와도 마지막 r 뒤 3초 전에는 누르지 않는다
            rig.go(dt, mag=0, reserve=30, confirm_new=True)
            self.assertFalse(rig.rl_ready())
            self.assertEqual(rig.reload()[1], [])
        rig.go(1, mag=0, reserve=30, confirm_new=True)                 # 3초
        self.assertTrue(rig.rl_ready())

    def test_reload_after_the_magazine_fills_and_empties_again(self):
        rig = WeaponRig()
        rig.ammo(0, 30)
        rig.reload()
        rig.go(1500, mag=30, reserve=0)                                # 재장전이 됐다(확정이 바뀐다)
        self.assertFalse(rig.rl_ready())
        rig.go(3000, mag=0, reserve=20)                                # 다시 탄창이 비었다
        self.assertTrue(rig.rl_ready())
        self.assertEqual(taps(rig.reload()[1]), [('tap', 'r', 'reload')])

    def test_not_while_the_game_auto_reload_wait_runs(self):
        rig = WeaponRig()
        rig.ammo(0, 30)
        rig.bb.set('ammo_reload_until_ns', int((rig.t_ms + 1500) * MS))
        self.assertFalse(rig.rl_ready())
        rig.go(1499, mag=0, reserve=30, confirm_new=False)
        self.assertFalse(rig.rl_ready())
        rig.go(1, mag=0, reserve=30, confirm_new=False)                # 대기가 지났다
        self.assertTrue(rig.rl_ready())
        rig.bb.set('ammo_reload_until_ns', None)

    def test_no_combat_signal_is_needed(self):
        rig = WeaponRig()
        rig.ammo(0, 30, combat=False)
        self.assertTrue(rig.rl_ready())
        rig = WeaponRig()
        rig.ammo(0, 30, combat=None)
        self.assertTrue(rig.rl_ready())

    def test_never_without_every_gate(self):
        cases = {
            'mag_left': lambda r: r.ammo(5, 30),
            'no_reserve': lambda r: r.ammo(0, 0),
            'menu': lambda r: (r.set_class('menu'), r.ammo(0, 30)),
            'dying': lambda r: (r.set_class('dead'), r.ammo(0, 30)),
            'hp_zero_signal': lambda r: r.ammo(0, 30, hp=0),
            'hp_dead_bb': lambda r: (r.ammo(0, 30), r.bb.set('hp_dead', True)),
            'signal_differs_mag': lambda r: (r.ammo(0, 30), r.observe(100, ammo_mag=3, ammo_reserve=30)),
            'signal_differs_reserve': lambda r: (r.ammo(0, 30), r.observe(100, ammo_mag=0, ammo_reserve=29)),
            'signal_missing': lambda r: (r.ammo(0, 30), r.observe(100)),
            'no_confirm': lambda r: r.observe(0, ammo_mag=0, ammo_reserve=30),
            'stale_frame': lambda r: (r.ammo(0, 30), r.bb.set('frame_age_ms', 500)),
        }
        for name, setup in cases.items():
            with self.subTest(name):
                rig = WeaponRig()
                setup(rig)
                self.assertFalse(rig.rl_ready())
                status, sent = rig.reload()
                self.assertIs(status, F)
                self.assertEqual(sent, [])
                self.assertEqual(rig.events, [])
                self.assertIsNone(rig.bb.get('ammo_reload'))

    def test_needs_the_card_clause_and_uses_mag_max(self):
        for name, card in (('no_weapon', WCard(weapon=False)), ('no_reload', WCard(reload=False))):
            with self.subTest(name):
                rig = WeaponRig(card)
                rig.ammo(0, 30)
                self.assertFalse(rig.rl_ready())
        rig = WeaponRig(WCard(reload=dict(RELOAD, mag_max=2)))
        rig.ammo(2, 30)
        self.assertTrue(rig.rl_ready())
        rig.ammo(3, 30)
        self.assertFalse(rig.rl_ready())
        rig = WeaponRig(WCard(reload=dict(RELOAD, gap_ms=500)))
        rig.ammo(0, 30)
        rig.reload()
        rig.go(500, mag=0, reserve=30, confirm_new=True)
        self.assertTrue(rig.rl_ready())

    def test_a_refused_tap_still_waits_the_gap(self):
        rig = WeaponRig()
        rig.ammo(0, 30)
        rig.refuse.add('tap')
        self.assertIs(rig.reload()[0], F)
        self.assertEqual(rig.kinds('reload'), [])
        self.assertFalse(rig.rl_ready())                               # 같은 확정이니 다시 누르지 않는다
        rig.go(3000, mag=0, reserve=30, confirm_new=True)              # 새 확정 + gap 뒤에야 다시
        self.assertTrue(rig.rl_ready())

    def test_switch_and_reload_do_not_fire_together(self):
        # 탄창 0·예비 > 0은 바꾸기가 아니라 재장전이다. (0, 0)은 재장전이 아니라 바꾸기다
        rig = WeaponRig()
        rig.ammo(0, 30)
        self.assertTrue(rig.rl_ready())
        self.assertFalse(rig.sw_ready())
        rig = WeaponRig()
        rig.ammo(0, 0)
        self.assertFalse(rig.rl_ready())
        self.assertTrue(rig.sw_ready())


class TreeTest(unittest.TestCase):
    @staticmethod
    def names(card) -> list:
        return [c.get('name') for c in mission_library(card)['task_mission']['children']]

    def test_branches_sit_after_draw_and_before_heal_and_combat(self):
        names = self.names(WCard(heal={'key': 'x'}))
        self.assertEqual(names[:6], ['mission_pitch', 'mission_draw', 'mission_weapon_switch', 'mission_reload',
                                     'mission_heal', 'mission_combat'])

    def test_branch_shapes_are_instant_guards(self):
        from agent.runtime import trees
        children = mission_library(WCard())['task_mission']['children']
        by_name = {c.get('name'): c for c in children}
        self.assertEqual(by_name['mission_weapon_switch'],
                         trees.guard('mission_weapon_switch', trees.cond('weapon_switch_ready'), trees.act('switch_weapon')))
        self.assertEqual(by_name['mission_reload'], trees.guard('mission_reload', trees.cond('reload_ready'), trees.act('tap_reload')))

    def test_each_subclause_removes_only_its_branch(self):
        full = self.names(WCard())
        self.assertEqual(self.names(WCard(switch=False)), [n for n in full if n != 'mission_weapon_switch'])
        self.assertEqual(self.names(WCard(reload=False)), [n for n in full if n != 'mission_reload'])
        self.assertEqual(self.names(WCard(weapon=False)), [n for n in full if n not in ('mission_weapon_switch', 'mission_reload')])
        self.assertEqual(self.names(WCard(switch=False, reload=False)), self.names(WCard(weapon=False)))

    def test_without_retreat_the_branches_follow_the_pitch_restore(self):
        names = self.names(WCard(retreat=False))
        self.assertEqual(names[:4], ['mission_pitch', 'mission_weapon_switch', 'mission_reload', 'mission_combat'])

    def test_reload_still_runs_without_a_combat_section(self):
        # 재장전은 전투 신호가 필요 없다: mission.combat이 없는 카드에서도 가지가 있다(웅크리기 뒤 맨 앞)
        card = WCard()
        card._mission = {'weapon': {'reload': dict(RELOAD)}, 'stealth': {'key': 'c'}}
        self.assertEqual(self.names(card), ['mission_crouch', 'mission_reload'])
        card._mission = {'weapon': {'reload': dict(RELOAD)}}
        self.assertEqual(self.names(card), ['mission_reload'])


if __name__ == '__main__':
    unittest.main()
