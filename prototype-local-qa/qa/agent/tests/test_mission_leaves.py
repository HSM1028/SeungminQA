"""runtime.mission_leaves 시험. 가짜 카드·가짜 Actuator·가짜 시계만 쓴다(OCR 없음)."""
import copy
import unittest

from agent.bt import TickContext, default_registry
from agent.contracts import Belief, Blackboard, Observation, Status
from agent.runtime.mission_leaves import _norm, register_mission_leaves

S, F, R = Status.SUCCESS, Status.FAILURE, Status.RUNNING

REG = default_registry()
register_mission_leaves(REG)

MISSION = {
    'prompt': {'roi': 'prompt', 'control': 'advance', 'deny': ['disabled', 'locked'], 'min_chars': 3,
               'fresh_ms': 1500, 'retry_ms': 1500, 'tries': 2, 'block_ms': 60000},
    'choice': {'control': 'advance', 'cooldown_ms': 1200, 'repeat_max': 3},
}


class FakeActuator:
    def __init__(self):
        self.intents = []
        self.accept = True
        self.last_look_ns = None

    def send(self, intent):
        self.intents.append(intent)
        return self.accept

    def stopped(self):
        return False

    def kinds(self):
        return [(i.kind, i.key) for i in self.intents]

    def taps(self):
        return [i for i in self.intents if i.kind == 'tap']


class FakeCard:
    def __init__(self, mission=MISSION, controls=None):
        self._mission = copy.deepcopy(mission)
        self.controls = controls or {'advance': {'key': 'f'}, 'forward': {'key': 'w'}}

    def mission(self):
        return copy.deepcopy(self._mission) if self._mission is not None else None

    def control(self, name):
        return self.controls.get(name)


class NoMissionCard:
    """mission 메서드가 없는 옛 카드."""

    def control(self, name):
        return {'key': 'f'} if name == 'advance' else None


def ns(ms):
    return int(ms * 1_000_000)


class Harness:
    def __init__(self, card=None):
        self.act = FakeActuator()
        self.bb = Blackboard()
        self.bb.set('belief', Belief('play', 'gameplay', 0, 1, 1.0))
        self.events = []
        self.now_ms = 0
        self.services = {'card': card if card is not None else FakeCard()}

    def ctx(self, now_ms=None):
        if now_ms is not None:
            self.now_ms = now_ms
        return TickContext(
            bb=self.bb, snap=self.bb.snapshot(), now_ns=ns(self.now_ms), actuator=self.act,
            emit=lambda src, kind, data: self.events.append((src, kind, dict(data))),
            services=self.services)

    def put_text(self, raw, t_ms, roi='prompt'):
        table = dict(self.bb.get('text') or {})
        table[roi] = {'text': ' '.join(raw.lower().split()), 'raw': raw, 't_ns': ns(t_ms)}
        self.bb.set('text', table)

    def put_obs(self, **signals):
        self.bb.set('obs', Observation(0, 1, 'play', 1.0, signals))

    def set_class(self, cls):
        self.bb.set('belief', Belief('s', cls, 0, 1, 1.0))

    def kinds(self, name):
        return [e for e in self.events if e[1] == name]


def cond(h, name, now_ms=None):
    return REG.get_condition(name).impl(h.ctx(now_ms))


def act(h, name, now_ms=None):
    return REG.get_action(name).impl(h.ctx(now_ms))


def new_press(h, now_ms=None):
    leaf = REG.get_action('press_prompt').impl()
    leaf.start(h.ctx(now_ms))
    return leaf


def tick(leaf, h, now_ms=None):
    return leaf.tick(h.ctx(now_ms))


class TestRegistration(unittest.TestCase):
    def test_leaves_registered_with_kinds(self):
        for name in ('prompt_usable', 'dialog_text_denied', 'choice_repeated'):
            self.assertIsNotNone(REG.get_condition(name), name)
        self.assertFalse(REG.get_action('press_prompt').instant)
        self.assertTrue(REG.get_action('press_choice').instant)

    def test_double_registration_raises(self):
        with self.assertRaises(ValueError):
            register_mission_leaves(REG)

    def test_normalize(self):
        self.assertEqual(_norm('  Press [F] -- to  Open! '), 'press f to open')


class TestPromptUsable(unittest.TestCase):
    def setUp(self):
        self.h = Harness()
        self.h.put_text('Press F to open', 1000)

    def test_true_when_all_hold(self):
        self.assertTrue(cond(self.h, 'prompt_usable', 1100))

    def test_card_without_mission(self):
        for card in (FakeCard(mission=None), NoMissionCard(), FakeCard(mission={'choice': {'control': 'advance'}})):
            h = Harness(card)
            h.put_text('Press F to open', 1000)
            self.assertFalse(cond(h, 'prompt_usable', 1100))

    def test_no_text_for_roi(self):
        h = Harness()
        self.assertFalse(cond(h, 'prompt_usable', 1100))
        h.put_text('Press F to open', 1000, roi='other')
        self.assertFalse(cond(h, 'prompt_usable', 1100))

    def test_stale_text(self):
        self.assertTrue(cond(self.h, 'prompt_usable', 2500))       # 1500ms 경계
        self.assertFalse(cond(self.h, 'prompt_usable', 2501))

    def test_too_short(self):
        self.h.put_text('F !', 1000)                               # 정규화하면 글자 1개
        self.assertFalse(cond(self.h, 'prompt_usable', 1100))

    def test_deny(self):
        self.h.put_text('Terminal DISABLED', 1000)
        self.assertFalse(cond(self.h, 'prompt_usable', 1100))

    def test_allow(self):
        card = FakeCard(mission={'prompt': {**MISSION['prompt'], 'allow': ['open', 'talk']}})
        h = Harness(card)
        h.put_text('Press F to open', 1000)
        self.assertTrue(cond(h, 'prompt_usable', 1100))
        h.put_text('Press F to pickup', 1000)
        self.assertFalse(cond(h, 'prompt_usable', 1100))

    def test_cyberpunk_card_reads_of_the_npc_prompt(self):
        # 24차(20261205-080558) NPC 앞 '[F] Continue conversation'을 prompt 영역에서 OCR로 읽은 실제 글자
        from pathlib import Path
        from agent.world.gamecard import GameCard
        card = GameCard.load(Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json')
        for raw, want in (('(F] Continue conversation', True), ('(F) [| continue conversatighf=', True),
                          ('FD (E) contingfieonversatign sa', False), ('CHAIR [F] Sit', False), ('= | «i', False)):
            with self.subTest(raw=raw):
                h = Harness(card)
                h.put_text(raw, 1000)
                self.assertEqual(cond(h, 'prompt_usable', 1100), want)
        h = Harness(card)
        h.put_text('(F] Continue conversation', 1000)
        leaf = new_press(h, 1000)
        h.put_text('(F] Continue conversation', 1100)
        self.assertEqual(tick(leaf, h, 1100), R)
        self.assertEqual(h.act.kinds(), [('tap', 'f')])

    def test_not_gameplay(self):
        for cls in ('dialog', 'loading', 'unknown'):
            self.h.set_class(cls)
            self.assertFalse(cond(self.h, 'prompt_usable', 1100), cls)

    def test_combat(self):
        self.h.put_obs(combat=True)
        self.assertFalse(cond(self.h, 'prompt_usable', 1100))
        self.h.put_obs(combat=False)
        self.assertTrue(cond(self.h, 'prompt_usable', 1100))

    def test_blocked_until(self):
        self.h.bb.set('mission_prompt', {'text': 'press f to open', 'tries': 2,
                                         'blocked': {'press f to open': ns(5000)}})
        self.assertFalse(cond(self.h, 'prompt_usable', 1100))
        self.h.put_text('Press F to open', 4900)
        self.assertFalse(cond(self.h, 'prompt_usable', 4999))
        self.assertTrue(cond(self.h, 'prompt_usable', 5000))       # until_ns 전에만 막는다
        self.h.put_text('Other prompt', 4900)
        self.h.bb.set('mission_prompt', {'text': '', 'tries': 0, 'blocked': {'press f to open': ns(9000)}})
        self.assertTrue(cond(self.h, 'prompt_usable', 5000))       # 다른 글자는 안 막힌다

    def test_talk_hold_block_stops_that_text(self):
        # TalkHold가 대화 없이 끝난 누름의 글자를 막는다(29차 bark)
        self.h.put_text('Press F to open', 4900)
        self.h.bb.set('talk_hold', {'active': False, 'block': {'text': 'press f to open', 'until_ns': ns(6000)}})
        self.assertFalse(cond(self.h, 'prompt_usable', 5000))
        self.h.bb.set('talk_hold', {'active': False, 'block': {'text': '(cue)', 'until_ns': ns(6000)}})
        self.assertTrue(cond(self.h, 'prompt_usable', 5000))


class TestDialogTextDenied(unittest.TestCase):
    def test_denied_fresh(self):
        h = Harness()
        h.put_text('Option Locked', 1000)
        self.assertTrue(cond(h, 'dialog_text_denied', 1100))

    def test_not_denied_stale_or_clean(self):
        h = Harness()
        h.put_text('Option Locked', 1000)
        self.assertFalse(cond(h, 'dialog_text_denied', 2600))
        h.put_text('Press F to open', 1000)
        self.assertFalse(cond(h, 'dialog_text_denied', 1100))

    def test_no_prompt_section(self):
        h = Harness(FakeCard(mission={'choice': {'control': 'advance'}}))
        h.put_text('Option Locked', 1000)
        self.assertFalse(cond(h, 'dialog_text_denied', 1100))
        self.assertFalse(cond(Harness(NoMissionCard()), 'dialog_text_denied', 1100))


class TestChoice(unittest.TestCase):
    def setUp(self):
        self.h = Harness()
        self.h.put_text('Choose reply', 1000)

    def test_press_choice_taps_once_and_counts(self):
        self.assertEqual(act(self.h, 'press_choice', 1100), S)
        self.assertEqual(self.h.act.kinds(), [('tap', 'f')])
        self.assertEqual(self.h.bb.get('mission_choice'), {'text': 'choose reply', 'count': 1})
        act(self.h, 'press_choice', 1200)
        self.assertEqual(self.h.bb.get('mission_choice'), {'text': 'choose reply', 'count': 2})

    def test_press_choice_resets_on_new_text(self):
        act(self.h, 'press_choice', 1100)
        act(self.h, 'press_choice', 1200)
        self.h.put_text('Something else', 1300)
        act(self.h, 'press_choice', 1400)
        self.assertEqual(self.h.bb.get('mission_choice'), {'text': 'something else', 'count': 1})

    def test_press_choice_without_text(self):
        act(self.h, 'press_choice', 1100)
        self.assertEqual(act(self.h, 'press_choice', 4000), S)     # 글자가 낡았다
        self.assertEqual(self.h.bb.get('mission_choice'), {'text': '', 'count': 1})

    def test_press_choice_without_prompt_section(self):
        h = Harness(FakeCard(mission={'choice': {'control': 'advance'}}))
        self.assertEqual(act(h, 'press_choice', 100), S)
        self.assertEqual(h.bb.get('mission_choice'), {'text': '', 'count': 1})

    def test_choice_repeated(self):
        self.assertFalse(cond(self.h, 'choice_repeated', 1100))
        for t in (1100, 1200):
            act(self.h, 'press_choice', t)
        self.assertFalse(cond(self.h, 'choice_repeated', 1250))    # 2 < repeat_max 3
        act(self.h, 'press_choice', 1300)
        self.assertTrue(cond(self.h, 'choice_repeated', 1350))
        self.h.put_text('Different', 1400)
        self.assertFalse(cond(self.h, 'choice_repeated', 1450))
        self.h.put_text('Choose reply', 1000)
        self.assertFalse(cond(self.h, 'choice_repeated', 3000))    # 글자가 낡았다

    def test_missing_sections(self):
        for card in (NoMissionCard(), FakeCard(mission=None), FakeCard(mission={'prompt': MISSION['prompt']})):
            h = Harness(card)
            h.put_text('Choose reply', 1000)
            h.bb.set('mission_choice', {'text': 'choose reply', 'count': 99})
            self.assertFalse(cond(h, 'choice_repeated', 1100))
            self.assertEqual(act(h, 'press_choice', 1100), F)
            self.assertEqual(h.act.intents, [])
        h = Harness(FakeCard(mission={'choice': {'control': 'advance'}}))
        h.bb.set('mission_choice', {'text': 'x', 'count': 99})
        self.assertFalse(cond(h, 'choice_repeated', 100))

    def test_enter_refused(self):
        for key in ('enter', 'Return', 'kp_enter'):
            h = Harness(FakeCard(controls={'advance': {'key': key}}))
            self.assertEqual(act(h, 'press_choice', 100), F)
            self.assertEqual(h.act.intents, [])
            self.assertIsNone(h.bb.get('mission_choice'))

    def test_rejected_send_is_failure(self):
        self.h.act.accept = False
        self.assertEqual(act(self.h, 'press_choice', 1100), F)
        self.assertIsNone(self.h.bb.get('mission_choice'))


class TestPressPrompt(unittest.TestCase):
    def setUp(self):
        self.h = Harness()

    def test_waits_for_read_after_start(self):
        self.h.put_text('Press F to open', 900)                    # 시작 전에 읽은 글자
        leaf = new_press(self.h, 1000)
        self.assertEqual(tick(leaf, self.h, 1100), R)
        self.assertEqual(self.h.act.intents, [])
        self.h.put_text('Press F to open', 1200)
        self.assertEqual(tick(leaf, self.h, 1250), R)
        self.assertEqual(self.h.act.kinds(), [('tap', 'f')])

    def test_waits_for_read_after_look(self):
        self.h.act.last_look_ns = ns(1150)
        leaf = new_press(self.h, 1000)
        self.h.put_text('Press F to open', 1100)                   # 시점을 돌리기 전에 읽었다
        self.assertEqual(tick(leaf, self.h, 1200), R)
        self.assertEqual(self.h.act.intents, [])
        self.h.put_text('Press F to open', 1300)
        tick(leaf, self.h, 1350)
        self.assertEqual(len(self.h.act.taps()), 1)

    def test_look_unknown_is_ignored(self):
        self.h.act.last_look_ns = None
        leaf = new_press(self.h, 1000)
        self.h.put_text('Press F to open', 1100)
        tick(leaf, self.h, 1150)
        self.assertEqual(len(self.h.act.taps()), 1)

    def test_fails_when_no_prompt_within_fresh_ms(self):
        leaf = new_press(self.h, 1000)
        self.assertEqual(tick(leaf, self.h, 2499), R)
        self.assertEqual(tick(leaf, self.h, 2500), F)
        self.assertEqual(self.h.act.intents, [])

    def test_unusable_text_is_not_pressed(self):
        leaf = new_press(self.h, 1000)
        self.h.put_text('Terminal disabled', 1100)
        self.assertEqual(tick(leaf, self.h, 1200), R)
        self.h.put_text('ab', 1300)
        self.assertEqual(tick(leaf, self.h, 1400), R)
        self.assertEqual(self.h.act.intents, [])
        self.assertEqual(tick(leaf, self.h, 2500), F)

    def test_taps_once_then_success_when_text_gone(self):
        leaf = new_press(self.h, 1000)
        self.h.put_text('Press F to open', 1100)
        self.assertEqual(tick(leaf, self.h, 1150), R)
        # retry_ms 안에는 더 누르지 않는다
        self.assertEqual(tick(leaf, self.h, 1200), R)
        self.assertEqual(tick(leaf, self.h, 2600), R)
        self.assertEqual(len(self.h.act.taps()), 1)
        self.assertEqual(self.h.act.taps()[0].tag, 'advance')
        self.assertEqual(self.h.kinds('prompt_pressed'),
                         [('bt', 'prompt_pressed', {'text': 'press f to open', 'tries': 1})])
        self.assertEqual(self.h.bb.get('mission_prompt'),
                         {'text': 'press f to open', 'tries': 1, 'blocked': {}})
        self.h.put_text('', 2700)                                  # retry_ms(2650) 뒤 읽기: 글자가 사라졌다
        self.assertEqual(tick(leaf, self.h, 2750), S)
        self.assertEqual(len(self.h.act.taps()), 1)

    def test_success_when_text_changes(self):
        leaf = new_press(self.h, 1000)
        self.h.put_text('Press F to open', 1100)
        tick(leaf, self.h, 1150)
        self.h.put_text('Press F to talk', 2700)
        self.assertEqual(tick(leaf, self.h, 2750), S)

    def test_same_text_retaps_then_blocks(self):
        leaf = new_press(self.h, 1000)
        self.h.put_text('Press F to open', 1100)
        tick(leaf, self.h, 1150)                                   # 1회 탭
        self.h.put_text('PRESS  [F] to open', 2700)                # 정규화하면 같은 글자
        self.assertEqual(tick(leaf, self.h, 2750), R)              # 2회 탭
        self.assertEqual(len(self.h.act.taps()), 2)
        self.assertEqual(self.h.bb.get('mission_prompt')['tries'], 2)
        self.h.put_text('Press F to open', 2800)                   # 두 번째 탭 + retry_ms(4250) 전
        self.assertEqual(tick(leaf, self.h, 4000), R)
        self.assertEqual(len(self.h.act.taps()), 2)
        self.h.put_text('Press F to open', 4300)
        self.assertEqual(tick(leaf, self.h, 4350), F)
        self.assertEqual(len(self.h.act.taps()), 2)
        self.assertEqual(self.h.kinds('prompt_blocked'),
                         [('bt', 'prompt_blocked', {'text': 'press f to open', 'tries': 2, 'block_ms': 60000})])
        state = self.h.bb.get('mission_prompt')
        self.assertEqual(state['blocked'], {'press f to open': ns(4350) + ns(60000)})
        self.h.put_text('Press F to open', 4400)
        self.assertFalse(cond(self.h, 'prompt_usable', 4450))      # 차단되어 이 안내는 더 안 누른다
        self.h.put_text('Press F to open', 64300)
        self.assertTrue(cond(self.h, 'prompt_usable', 64400))      # until_ns(64350) 뒤에는 풀린다

    def test_stale_read_after_tap_fails_eventually(self):
        leaf = new_press(self.h, 1000)
        self.h.put_text('Press F to open', 1100)
        tick(leaf, self.h, 1150)
        self.assertEqual(tick(leaf, self.h, 3000), R)              # retry_ms 지남, 새 읽기 없음
        self.assertEqual(tick(leaf, self.h, 4150), F)              # retry_ms + fresh_ms
        self.assertEqual(self.h.kinds('prompt_blocked'), [])

    def test_halt_releases_pressed_key(self):
        leaf = new_press(self.h, 1000)
        self.h.put_text('Press F to open', 1100)
        tick(leaf, self.h, 1150)
        leaf.halt(self.h.ctx(1200))
        self.assertEqual(self.h.act.kinds(), [('tap', 'f'), ('release', 'f')])

    def test_halt_without_press_sends_nothing(self):
        leaf = new_press(self.h, 1000)
        leaf.halt(self.h.ctx(1100))
        self.assertEqual(self.h.act.intents, [])

    def test_restart_resets_state(self):
        leaf = new_press(self.h, 1000)
        self.h.put_text('Press F to open', 1100)
        tick(leaf, self.h, 1150)
        leaf.start(self.h.ctx(5000))
        self.h.put_text('Press F to open', 5100)
        tick(leaf, self.h, 5150)
        self.assertEqual(self.h.bb.get('mission_prompt')['tries'], 1)
        self.assertEqual(len(self.h.act.taps()), 2)

    def test_rejected_tap_is_failure(self):
        leaf = new_press(self.h, 1000)
        self.h.put_text('Press F to open', 1100)
        self.h.act.accept = False
        self.assertEqual(tick(leaf, self.h, 1150), F)
        self.assertEqual(self.h.kinds('prompt_pressed'), [])

    def test_card_without_prompt_section(self):
        for card in (NoMissionCard(), FakeCard(mission=None), FakeCard(mission={'choice': {'control': 'advance'}})):
            h = Harness(card)
            h.put_text('Press F to open', 1100)
            leaf = new_press(h, 1000)
            self.assertEqual(tick(leaf, h, 1150), F)
            self.assertEqual(h.act.intents, [])

    def test_missing_control_is_failure(self):
        h = Harness(FakeCard(controls={'forward': {'key': 'w'}}))
        h.put_text('Press F to open', 1100)
        leaf = new_press(h, 1000)
        self.assertEqual(tick(leaf, h, 1150), F)
        self.assertEqual(h.act.intents, [])

    def test_enter_key_is_refused(self):
        for key in ('enter', 'Return', 'numpad_enter'):
            h = Harness(FakeCard(controls={'advance': {'key': key}}))
            leaf = new_press(h, 1000)
            h.put_text('Press F to open', 1100)
            self.assertEqual(tick(leaf, h, 1150), F, key)
            self.assertEqual(h.act.intents, [], key)
            leaf.halt(h.ctx(1200))
            self.assertEqual(h.act.intents, [], key)


CUE_MISSION = {'prompt': {**MISSION['prompt'], 'cue_m': 50}}
CUE_X_MISSION = {'prompt': {**MISSION['prompt'], 'cue_m': 50, 'cue_x': {'origin': 0.431, 'step': 0.066}}}
CONTINUE_X = (0.431, 0.4313)        # 27차 3706, 30차 5465·5481장의 F 상자 x / 1280, 합성 시험(test_prompt_cue)의 값
TALK_X = (0.497, 0.4969)            # 28차 3898, 30차 663·5088·6235장


class TestPromptCueX(unittest.TestCase):
    """30차 20261205-101106: 서 있는 NPC '[F] Talk' 실패의 '(cue)' 차단이 181.9~183초 보닛 NPC '[F] Continue conversation'을 막았다.
    F 상자 x 구간으로 차단 키를 가른다."""

    def setUp(self):
        self.h = Harness(FakeCard(mission=CUE_X_MISSION))
        self.h.bb.set('objective_dist', {'m': None, 'raw': '', 'valid': False, 't_ns': 0, 'stable_m': 10, 'stable_t_ns': 0,
                                         'reads': 1})

    def obs(self, t_ms, x):
        self.h.bb.set('obs', Observation(ns(t_ms), 1, 'play', 1.0, {'prompt_cue': True, 'prompt_cue_x': x, 'combat': False}))

    def key(self, x):
        from agent.runtime.mission_leaves import _cue_key
        return _cue_key(CUE_X_MISSION['prompt'], Observation(0, 1, 'play', 1.0, {'prompt_cue_x': x}))

    def test_measured_x_fall_in_two_buckets_with_margin(self):
        for x in CONTINUE_X:
            self.assertEqual(self.key(x), '(cue@43)')
            self.assertEqual(self.key(x + 0.03), '(cue@43)')                # 흔들림 0.03(38 px)에도 쪼개지지 않는다
            self.assertEqual(self.key(x - 0.03), '(cue@43)')
        for x in TALK_X:
            self.assertEqual(self.key(x), '(cue@50)')
            self.assertEqual(self.key(x + 0.03), '(cue@50)')
            self.assertEqual(self.key(x - 0.03), '(cue@50)')
        for bad in (-1.0, None, True, 1.5):                                  # 못 맞췄거나 잘못된 값은 예전 키
            self.assertEqual(self.key(bad), '(cue)')
        from agent.runtime.mission_leaves import _cue_key
        self.assertEqual(_cue_key(MISSION['prompt'], Observation(0, 1, 'play', 1.0, {'prompt_cue_x': 0.431})), '(cue)')

    def test_talk_block_does_not_block_continue_conversation(self):
        self.h.bb.set('talk_hold', {'active': False, 'block': {'text': '(cue@50)', 'until_ns': ns(200_000)}})
        self.obs(1000, TALK_X[0])
        self.assertFalse(cond(self.h, 'prompt_cue_near', 1000))
        self.obs(1000, CONTINUE_X[0])
        self.assertTrue(cond(self.h, 'prompt_cue_near', 1000))

    def test_press_records_and_blocks_the_bucket_key(self):
        self.obs(1000, TALK_X[0])
        leaf = REG.get_action('press_prompt_cue').impl()
        leaf.start(self.h.ctx(1000))
        self.obs(1100, TALK_X[0])
        self.assertEqual(tick(leaf, self.h, 1100), R)
        self.assertEqual(self.h.bb.get('mission_prompt')['text'], '(cue@50)')
        self.assertEqual(self.h.events[-1][2], {'text': '(cue@50)', 'tries': 1})
        for t in (2700, 4300):                                               # 남아 있으면 다시 누르고, tries를 넘으면 그 구간만 막는다
            self.obs(t, TALK_X[0])
            tick(leaf, self.h, t)
        self.assertEqual(set(self.h.bb.get('mission_prompt')['blocked']), {'(cue@50)'})
        self.obs(4400, CONTINUE_X[0])
        self.assertTrue(cond(self.h, 'prompt_cue_near', 4400))


class TestPromptCue(unittest.TestCase):
    """안내 키 상자 신호로 누르기(25차 20261205-082910: 2 Hz OCR이 0.3~0.5초 안내를 놓쳤다)."""

    def setUp(self):
        self.h = Harness(FakeCard(mission=CUE_MISSION))
        self.dist(10)

    def dist(self, m, t_ms=0):
        self.h.bb.set('objective_dist', {'m': None, 'raw': '', 'valid': False, 't_ns': ns(t_ms),
                                         'stable_m': m, 'stable_t_ns': ns(t_ms), 'reads': 1})

    def obs(self, t_ms, cue=True, combat=False):
        self.h.bb.set('obs', Observation(ns(t_ms), 1, 'play', 1.0, {'prompt_cue': cue, 'combat': combat}))

    def test_near_needs_cue_distance_and_cue_m(self):
        self.obs(1000)
        self.assertTrue(cond(self.h, 'prompt_cue_near', 1000))
        self.obs(1000, cue=False)
        self.assertFalse(cond(self.h, 'prompt_cue_near', 1000))
        self.obs(1000)
        self.dist(60)
        self.assertFalse(cond(self.h, 'prompt_cue_near', 1000))
        self.dist(50, t_ms=-600_000)                                # 낡아도 쓴다(바로 옆이면 마커가 가려 못 읽는다)
        self.assertTrue(cond(self.h, 'prompt_cue_near', 1000))
        self.dist(None)
        self.assertFalse(cond(self.h, 'prompt_cue_near', 1000))
        h = Harness()                                               # cue_m이 없다
        h.bb.set('obs', Observation(ns(1000), 1, 'play', 1.0, {'prompt_cue': True}))
        self.assertFalse(cond(h, 'prompt_cue_near', 1000))

    def test_talk_hold_block_stops_the_cue(self):
        # 29차 20261205-095131: 서 있는 NPC의 '[F] Talk'을 5.4초마다 49번 눌렀다
        self.obs(1000)
        self.h.bb.set('talk_hold', {'active': False, 'block': {'text': '(cue)', 'until_ns': ns(61_000)}})
        self.assertFalse(cond(self.h, 'prompt_cue_near', 1000))
        self.obs(61_000)
        self.assertTrue(cond(self.h, 'prompt_cue_near', 61_000))
        self.h.bb.set('talk_hold', {'active': False, 'block': {'text': 'talk', 'until_ns': ns(99_000)}})
        self.assertTrue(cond(self.h, 'prompt_cue_near', 61_000))

    def test_near_needs_gameplay_out_of_combat(self):
        self.obs(1000, combat=True)
        self.assertFalse(cond(self.h, 'prompt_cue_near', 1000))
        self.obs(1000)
        self.h.set_class('dialog')
        self.assertFalse(cond(self.h, 'prompt_cue_near', 1000))

    def press(self, now_ms):
        leaf = REG.get_action('press_prompt_cue').impl()
        leaf.start(self.h.ctx(now_ms))
        return leaf

    def test_taps_on_a_frame_after_start_then_success_when_gone(self):
        self.obs(1000)
        leaf = self.press(1000)
        self.assertEqual(tick(leaf, self.h, 1050), R)               # 시작보다 뒤 프레임을 기다린다
        self.obs(1100)
        self.assertEqual(tick(leaf, self.h, 1100), R)
        self.assertEqual(self.h.act.kinds(), [('tap', 'f')])
        self.assertEqual(self.h.kinds('prompt_pressed')[-1][2], {'text': '(cue)', 'tries': 1})
        self.assertEqual(self.h.bb.get('talk_pressed_ns'), ns(1100))  # TalkHold가 대화 유지를 시작한다
        self.obs(2700, cue=False)                                   # 대화가 열려 안내가 사라졌다
        self.assertEqual(tick(leaf, self.h, 2700), S)

    def test_waits_for_a_frame_after_the_last_look(self):
        self.h.act.last_look_ns = ns(1200)
        self.obs(1100)
        leaf = self.press(1000)
        self.assertEqual(tick(leaf, self.h, 1150), R)
        self.assertEqual(self.h.act.kinds(), [])
        self.obs(1300)
        tick(leaf, self.h, 1300)
        self.assertEqual(self.h.act.kinds(), [('tap', 'f')])

    def test_fails_without_a_cue_frame_within_fresh_ms(self):
        leaf = self.press(1000)
        self.obs(1100, cue=False)
        self.assertEqual(tick(leaf, self.h, 2400), R)
        self.assertEqual(tick(leaf, self.h, 2500), F)
        self.assertEqual(self.h.act.kinds(), [])
        self.assertIsNone(self.h.bb.get('talk_pressed_ns'))

    def test_cue_that_stays_is_blocked_after_tries(self):
        self.obs(1100)
        leaf = self.press(1000)
        tick(leaf, self.h, 1100)
        self.obs(2700)
        self.assertEqual(tick(leaf, self.h, 2700), R)               # 아직 있다: 두 번째 탭
        self.obs(4300)
        self.assertEqual(tick(leaf, self.h, 4300), F)
        self.assertEqual(len(self.h.act.taps()), 2)
        self.assertEqual(self.h.kinds('prompt_blocked')[-1][2], {'text': '(cue)', 'tries': 2, 'block_ms': 60000})
        self.obs(4400)
        self.assertFalse(cond(self.h, 'prompt_cue_near', 4400))     # 60초 차단
        self.obs(64_400)
        self.assertTrue(cond(self.h, 'prompt_cue_near', 64_400))

    def test_without_cue_m_or_control_the_action_fails(self):
        h = Harness(FakeCard(mission={'choice': {'control': 'advance'}}))
        leaf = REG.get_action('press_prompt_cue').impl()
        leaf.start(h.ctx(0))
        self.assertEqual(leaf.tick(h.ctx(0)), F)


if __name__ == '__main__':
    unittest.main()
