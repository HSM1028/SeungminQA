import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent.contracts import EVENT_DATA, EVENT_KINDS
from agent.spikes import input_watchdog as wd
from agent.spikes.input_watchdog import GAMEPLAY_BELIEFS, Watch


def ev(sec, kind, /, **data):
    return {'t_ns': int(sec * 1e9), 'kind': kind, 'data': data}


def intent(sec, key, kind='tap', tag=''):
    return ev(sec, 'intent', key=key, kind=kind, tag=tag)


def feed(watch, *events):
    for e in events:
        why = watch.feed(e)
        if why:
            return why
    return None


def fighting(watch=None):
    w = watch or Watch()
    assert feed(w, ev(0, 'belief_change', **{'from': 'unknown', 'to': 'gameplay'}), ev(1, 'combat_start')) is None
    return w


class CrouchTest(unittest.TestCase):
    def test_combat_gameplay_press_allowed(self):
        self.assertIsNone(feed(fighting(), intent(2, 'c')))

    def test_out_of_combat_press_violates(self):
        w = Watch()
        feed(w, ev(0, 'belief_change', **{'from': 'unknown', 'to': 'gameplay'}))
        self.assertIsNotNone(feed(w, intent(1, 'c')))

    def test_stealth_press_allowed_out_of_combat_in_gameplay(self):
        w = Watch()
        feed(w, ev(0, 'belief_change', **{'from': 'unknown', 'to': 'gameplay'}))
        self.assertIsNone(feed(w, intent(1, 'c', tag='crouch')))
        self.assertTrue(w.crouched)

    def test_stealth_press_outside_gameplay_violates(self):
        self.assertIsNotNone(feed(Watch(), intent(1, 'c', tag='crouch')))
        self.assertIsNotNone(feed(fighting(), ev(2, 'belief_change', **{'from': 'gameplay', 'to': 'death'}),
                                  intent(3, 'c', tag='crouch')))

    def test_stealth_crouch_then_combat_stand_up(self):
        w = Watch()
        self.assertIsNone(feed(w, ev(0, 'belief_change', **{'from': 'unknown', 'to': 'gameplay'}),
                               intent(1, 'c', tag='crouch'), ev(2, 'combat_start'), ev(10, 'combat_end'), intent(11, 'c')))
        self.assertFalse(w.crouched)

    def test_combat_menu_press_violates(self):
        self.assertIsNotNone(feed(fighting(), ev(2, 'belief_change', **{'from': 'gameplay', 'to': 'pause_menu'}),
                                  intent(3, 'c')))

    def test_stand_up_once_within_3s_after_combat(self):
        w = fighting()
        self.assertIsNone(feed(w, intent(2, 'c'), ev(10, 'combat_end'), intent(12.9, 'c')))
        self.assertEqual(w.counts['c_stand'], 1)
        self.assertIsNotNone(feed(w, intent(12.95, 'c')))

    def test_stand_up_after_3s_violates(self):
        self.assertIsNotNone(feed(fighting(), intent(2, 'c'), ev(10, 'combat_end'), intent(13.1, 'c')))

    def test_stand_up_without_crouch_violates(self):
        self.assertIsNotNone(feed(fighting(), ev(10, 'combat_end'), intent(11, 'c')))

    def test_even_presses_mean_standing(self):
        self.assertIsNotNone(feed(fighting(), intent(2, 'c'), intent(3, 'c'), ev(10, 'combat_end'), intent(11, 'c')))

    def test_death_resets_crouch(self):
        self.assertIsNotNone(feed(fighting(), intent(2, 'c'),
                                  ev(3, 'belief_change', **{'from': 'gameplay', 'to': 'death'}),
                                  ev(4, 'combat_end'),
                                  ev(5, 'belief_change', **{'from': 'death', 'to': 'gameplay'}),
                                  intent(6, 'c')))

    def test_stand_up_outside_gameplay_violates(self):
        self.assertIsNotNone(feed(fighting(), intent(2, 'c'), ev(10, 'combat_end'),
                                  ev(10.5, 'belief_change', **{'from': 'gameplay', 'to': 'pause_menu'}),
                                  intent(11, 'c')))


def c_sent(sec):
    return ev(sec, 'input_sent', key='c', down=True, tag='combat_crouch')


def c_rejected(sec, reason='not_foreground'):
    return ev(sec, 'input_rejected', reason=reason, kind='tap', key='c')


class CrouchRejectTest(unittest.TestCase):
    """거절된 c(63차: not_foreground)는 홀짝에 세지 않는다."""

    def test_rejected_press_keeps_stance_and_count(self):
        w = fighting()
        self.assertIsNone(feed(w, intent(2, 'c'), c_rejected(2.004)))
        self.assertFalse(w.crouched)
        self.assertEqual(w.counts['c'], 0)
        self.assertIsNotNone(feed(w, ev(10, 'combat_end'), intent(11, 'c')))     # 서 있으니 일어서기 예외 없음

    def test_rejected_second_press_leaves_crouched(self):
        w = fighting()
        feed(w, intent(2, 'c'), c_sent(2.01), intent(4, 'c'), c_rejected(4.004))
        self.assertTrue(w.crouched)
        self.assertIsNone(feed(w, ev(10, 'combat_end'), intent(11, 'c')))

    def test_accepted_press_is_not_undone_by_a_later_rejection(self):
        w = fighting()
        feed(w, intent(2, 'c'), c_sent(2.01), intent(3, 'c'), c_sent(3.01), intent(5, 'c'), c_rejected(5.004))
        self.assertFalse(w.crouched)
        self.assertEqual(w.counts['c'], 2)

    def test_rejected_stand_up_can_be_retried_in_the_same_window(self):
        w = fighting()
        self.assertIsNone(feed(w, intent(2, 'c'), c_sent(2.01), ev(10, 'combat_end'), intent(11, 'c'), c_rejected(11.004),
                               intent(12.5, 'c'), c_sent(12.51)))
        self.assertFalse(w.crouched)
        self.assertEqual(w.counts['c_stand'], 1)
        self.assertIsNotNone(feed(w, intent(12.9, 'c')))

    def test_rejected_stand_up_does_not_extend_the_window(self):
        w = fighting()
        feed(w, intent(2, 'c'), c_sent(2.01), ev(10, 'combat_end'), intent(11, 'c'), c_rejected(11.004))
        self.assertIsNotNone(feed(w, intent(13.1, 'c')))

    def test_rejection_that_arrives_before_its_intent(self):
        w = fighting()
        self.assertIsNone(feed(w, c_rejected(2.0), intent(2.001, 'c')))
        self.assertFalse(w.crouched)
        self.assertEqual(w.counts['c'], 0)
        feed(w, intent(4, 'c'))
        self.assertTrue(w.crouched)

    def test_rejected_press_outside_gameplay_still_violates_at_intent(self):
        w = Watch()
        feed(w, ev(0, 'belief_change', **{'from': 'unknown', 'to': 'gameplay'}))
        self.assertIsNotNone(feed(w, intent(1, 'c')))

    def test_death_forgets_unanswered_presses(self):
        w = fighting()
        feed(w, intent(2, 'c'), ev(3, 'belief_change', **{'from': 'gameplay', 'to': 'death'}), c_rejected(3.1))
        self.assertFalse(w.crouched)


def down(sec):
    return ev(sec, 'input_sent', key='mouse_right', down=True)


def up(sec):
    return ev(sec, 'input_sent', key='mouse_right', down=False)


class AdsTest(unittest.TestCase):
    def test_hold_in_combat_allowed_and_timed(self):
        w = fighting()
        self.assertIsNone(feed(w, intent(2, 'mouse_right', 'hold'), down(2), up(4)))
        self.assertAlmostEqual(w.holds['mouse_right'].total_ns / 1e9, 2.0)
        self.assertEqual(w.counts['mouse_right'], 1)

    def test_press_out_of_combat_violates(self):
        w = Watch()
        feed(w, ev(0, 'belief_change', **{'from': 'unknown', 'to': 'gameplay'}))
        self.assertIsNotNone(feed(w, intent(1, 'mouse_right', 'hold')))
        self.assertIsNotNone(Watch().feed(down(1)))

    def test_release_intent_out_of_combat_allowed(self):
        self.assertIsNone(feed(Watch(), intent(1, 'mouse_right', 'release')))

    def test_released_within_half_second_after_combat_end(self):
        self.assertIsNone(feed(fighting(), down(2), ev(5, 'combat_end'), up(5.4), ev(9, 'frame')))

    def test_released_by_input_released_event(self):
        self.assertIsNone(feed(fighting(), down(2), ev(5, 'combat_end'),
                               ev(5.3, 'input_released', keys=['mouse_right'], reason='release_all'), ev(9, 'frame')))

    def test_late_release_violates(self):
        self.assertIsNotNone(feed(fighting(), down(2), ev(5, 'combat_end'), up(5.6)))

    def test_still_held_after_leaving_gameplay_violates(self):
        self.assertIsNotNone(feed(fighting(), down(2),
                                  ev(5, 'belief_change', **{'from': 'gameplay', 'to': 'death'}), ev(6, 'frame')))

    def test_no_later_event_uses_wall_clock(self):
        w = fighting()
        feed(w, down(2), ev(5, 'combat_end'))
        self.assertIsNone(w.tick(100.0))
        self.assertIsNotNone(w.tick(102.0))

    def test_session_end_while_held_violates(self):
        self.assertIsNotNone(feed(fighting(), down(2), ev(5, 'combat_end'), ev(5.7, 'session_end')))


class OtherKeysTest(unittest.TestCase):
    def test_fire_needs_combat(self):
        self.assertIsNone(feed(fighting(), intent(2, 'mouse_left', tag='fire')))
        self.assertIsNotNone(feed(Watch(), intent(2, 'mouse_left', tag='fire')))
        self.assertIsNone(feed(Watch(), intent(2, 'mouse_left', tag='macro')))
        self.assertIsNotNone(feed(Watch(), ev(2, 'fire_reticle_red')))

    def test_heal_and_weapon_need_combat(self):
        for key in ('x', '1', '2', '3'):
            self.assertIsNone(feed(fighting(), intent(2, key)), key)
            self.assertIsNotNone(feed(fighting(), ev(2, 'combat_end'), intent(3, key)), key)

    def test_back_and_reload_need_gameplay_only(self):
        for key in ('s', 'r'):
            self.assertIsNone(feed(fighting(), ev(2, 'combat_end'), intent(3, key)), key)
            self.assertIsNotNone(feed(Watch(), intent(3, key)), key)

    def test_unlisted_keys_always_violate(self):
        for key in ('4', '0', 'enter', 'e', 'f5', 'tab', 'alt'):
            self.assertIsNotNone(feed(fighting(), intent(2, key)), key)

    def test_walking_and_menu_keys_allowed(self):
        self.assertIsNone(feed(fighting(), intent(2, 'w', 'hold'), intent(2, 'shift', 'hold'), intent(3, 'space'),
                               intent(4, 'f'), intent(5, 'escape', tag='macro')))

    def test_dying_to_gameplay_violates(self):
        self.assertIsNotNone(feed(Watch(), ev(1, 'belief_change', **{'from': 'dying', 'to': 'gameplay'})))


def lmb(sec, down_, tag='fire', proc=None):
    data = dict(key='mouse_left', down=down_, tag=tag)
    if proc is not None:
        data['proc_ns'] = int(proc * 1e9)
    return ev(sec, 'input_sent', **data)


class MouseLeftHoldTest(unittest.TestCase):
    def test_short_presses_in_combat_allowed(self):
        w = fighting()
        self.assertIsNone(feed(w, intent(2, 'mouse_left', 'hold', 'fire'), lmb(2, True), lmb(2.45, False),
                               lmb(3, True), lmb(3.08, False)))
        self.assertAlmostEqual(w.holds['mouse_left'].longest_ns / 1e9, 0.45)

    def test_over_500ms_violates(self):
        self.assertIsNotNone(feed(fighting(), lmb(2, True), lmb(2.56, False)))

    def test_process_clock_measures_length(self):
        self.assertIsNone(feed(fighting(), lmb(2, True, proc=10), lmb(2.6, False, proc=10.4)))
        self.assertIsNotNone(feed(fighting(), lmb(2, True, proc=10), lmb(2.4, False, proc=10.6)))

    def test_still_held_violates_on_later_event_or_wall_clock(self):
        self.assertIsNotNone(feed(fighting(), lmb(2, True), ev(3, 'frame')))
        w = fighting()
        feed(w, lmb(2, True))
        self.assertIsNone(w.tick(100.0))
        self.assertIsNotNone(w.tick(102.0))

    def test_released_within_0_3s_after_combat_end(self):
        self.assertIsNone(feed(fighting(), lmb(2, True), ev(2.1, 'combat_end'), lmb(2.35, False), ev(9, 'frame')))

    def test_held_over_0_3s_after_leaving_violates(self):
        self.assertIsNotNone(feed(fighting(), lmb(2, True), ev(2.1, 'combat_end'), lmb(2.45, False)))
        self.assertIsNotNone(feed(fighting(), lmb(2, True),
                                  ev(2.05, 'belief_change', **{'from': 'gameplay', 'to': 'death'}), ev(2.7, 'frame')))

    def test_macro_click_ignored(self):
        self.assertIsNone(feed(Watch(), intent(1, 'mouse_left', tag='macro'), lmb(1, True, 'macro'), ev(9, 'frame')))

    def test_release_intent_out_of_combat_allowed(self):
        self.assertIsNone(feed(Watch(), intent(1, 'mouse_left', 'release', 'fire')))


class WeaponTest(unittest.TestCase):
    def test_three_presses_in_2s_allowed_fourth_violates(self):
        w = fighting()
        self.assertIsNone(feed(w, intent(2, '1'), intent(2.5, '1'), intent(3, '1'), intent(3.2, '2')))
        self.assertIsNotNone(feed(w, intent(3.9, '1')))

    def test_spread_presses_allowed(self):
        self.assertIsNone(feed(fighting(), *[intent(2 + i * 0.7, '3') for i in range(8)]))


class SkillTest(unittest.TestCase):
    COOLDOWN = {'mouse_middle': 30, 'ctrl': 3, 'q': 20}

    def test_combat_press_allowed_after_cooldown(self):
        for key, sec in self.COOLDOWN.items():
            self.assertIsNone(feed(fighting(), intent(2, key), intent(2 + sec, key), intent(2 + 2 * sec, key)), key)

    def test_press_within_cooldown_violates(self):
        for key, sec in self.COOLDOWN.items():
            self.assertIsNotNone(feed(fighting(), intent(2, key), intent(2 + sec - 0.1, key)), key)

    def test_out_of_combat_violates(self):
        for key in self.COOLDOWN:
            self.assertIsNotNone(feed(Watch(), intent(1, key)), key)
            self.assertIsNotNone(feed(fighting(), ev(2, 'combat_end'), intent(3, key)), key)
            self.assertIsNotNone(feed(fighting(), ev(2, 'belief_change', **{'from': 'gameplay', 'to': 'death'}),
                                      intent(3, key)), key)

    def test_cooldowns_are_per_key_and_release_ignored(self):
        self.assertIsNone(feed(fighting(), intent(2, 'ctrl'), intent(2.5, 'q'), intent(2.6, 'mouse_middle'),
                               ev(2.7, 'combat_end'), intent(3, 'ctrl', 'release')))


class HolocallTest(unittest.TestCase):
    def call(self, w):
        return feed(w, ev(2, 'belief_change', **{'from': 'gameplay', 'to': 'holocall'}))

    def test_combat_keys_during_call_follow_agent(self):
        w = fighting()
        self.assertIsNone(self.call(w))
        self.assertIsNone(feed(w, intent(3, 'c', tag='combat_crouch'), intent(4, 'x'), intent(5, '2'),
                               intent(6, 'mouse_left', tag='fire')))

    def test_out_of_combat_c_during_call_still_violates(self):
        w = fighting()
        feed(w, ev(1.5, 'combat_end'))
        self.call(w)
        self.assertIsNotNone(feed(w, intent(9, 'c', tag='combat_crouch')))

    def test_beliefs_match_card_gameplay_class(self):
        card = json.loads((Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json')
                          .read_text(encoding='utf-8'))
        self.assertEqual(set(GAMEPLAY_BELIEFS), {k for k, v in card['states'].items() if v.get('class') == 'gameplay'})


def ls_begin(sec, detail=None):
    """detail을 안 주면 {'max_down': 30, 'verify_only': True}. 감시기는 max_down을 무시하고 카드 값을 쓴다. detail=''처럼 dict가 아닌 값도 그대로 보낸다."""
    return ev(sec, 'load_save_step', phase='P0', action='begin',
              detail={'max_down': 30, 'verify_only': True} if detail is None else detail)


def ls_end(sec, result='loaded'):
    return ev(sec, 'load_save_end', result=result, reason='', phase='P5', matched=None, counts={}, elapsed_ms=1)


def ls(sec, key, kind='tap'):
    return intent(sec, key, kind, 'load_save')


def ls_point(sec, kind='point'):
    return ev(sec, 'intent', kind=kind, key=None, x=0.13, y=0.5, dx=0, dy=0, ms=0, tag='load_save')


def card_watch(card_down=30):
    """카드의 save_load.max_down을 card_down으로 바꿔 끼운 감시기(진짜 카드 파일을 읽지 않는다)."""
    return Watch(max_down_for=lambda game: card_down)


def opened(watch=None, detail=None, card_down=30):
    w = watch or card_watch(card_down)
    assert feed(w, ls_begin(0.1, detail)) is None
    return w


class LoadSaveContractTest(unittest.TestCase):
    def test_events_registered_in_both_tables(self):
        for kind, keys in (('load_save_step', 'phase, action, detail'),
                           ('load_save_end', 'result, reason, phase, matched, counts, elapsed_ms')):
            self.assertIn(kind, EVENT_KINDS)
            self.assertEqual(EVENT_DATA[kind], keys)
        self.assertEqual(set(EVENT_DATA), set(EVENT_KINDS))


class LoadSaveWindowTest(unittest.TestCase):
    def test_allowed_sequence_inside_window(self):
        w = opened()
        self.assertIsNone(feed(w, ls_point(1), ls_point(1.1, 'move'), ls_point(1.5, 'move'), ls(2, 'mouse_left'),
                               ls_point(3), ls(4, 'down'), ls(4.2, 'down'), ls(5, 'mouse_left'), ls(6, 'escape'),
                               ls_end(7)))
        self.assertFalse(w.load_save_open)

    def test_not_in_combat_needed(self):
        self.assertIsNone(feed(opened(), ls(1, 'mouse_left')))
        self.assertIsNone(feed(opened(fighting()), ls(2, 'mouse_left')))

    def test_release_of_allowed_key_violates(self):
        for key in ('mouse_left', 'escape', 'down'):
            self.assertIsNotNone(feed(opened(), ls(1.1, key, 'release')), key)

    def test_click_input_sent_inside_window_passes(self):
        self.assertIsNone(feed(opened(), ls(1, 'mouse_left'), lmb(1, True, 'load_save'), lmb(1.08, False, 'load_save'),
                               ev(5, 'frame')))

    def test_intent_before_begin_violates(self):
        for e in (ls(1, 'mouse_left'), ls(1, 'escape'), ls(1, 'down'), ls_point(1), ls_point(1, 'move')):
            self.assertIsNotNone(feed(Watch(), e), e)
            self.assertIsNotNone(feed(fighting(), e), e)

    def test_intent_after_end_violates(self):
        w = opened()
        self.assertIsNone(feed(w, ls(1, 'mouse_left'), ls_end(2)))
        self.assertIsNotNone(feed(w, ls(3, 'mouse_left')))
        self.assertIsNotNone(feed(w, ls_point(4)))

    def test_keys_outside_the_closed_list_violate(self):
        for key in ('x', '3', '9', '0', 'enter', 'f5', '1', 'c', 'q', 'ctrl', 'mouse_right', 'w'):
            self.assertIsNotNone(feed(opened(), ls(1, key)), key)
            self.assertIsNotNone(feed(opened(fighting()), ls(1, key)), key)
            self.assertIsNotNone(feed(opened(), ls(1, key, 'release')), key)

    def test_other_kinds_violate(self):
        self.assertIsNotNone(feed(opened(), ev(1, 'intent', kind='release_all', key=None, tag='load_save')))

    def test_hold_violates_even_for_allowed_keys(self):
        for key in ('mouse_left', 'escape', 'down'):
            self.assertIsNotNone(feed(opened(), ls(1, key, 'hold')), key)

    def test_limit_mouse_left_two(self):
        w = opened()
        self.assertIsNone(feed(w, ls(1, 'mouse_left'), ls(2, 'mouse_left')))
        self.assertIsNotNone(feed(w, ls(3, 'mouse_left')))

    def test_limit_escape_one(self):
        w = opened()
        self.assertIsNone(feed(w, ls(1, 'escape')))
        self.assertIsNotNone(feed(w, ls(2, 'escape')))

    def test_limit_down_thirty(self):
        w = opened()
        self.assertIsNone(feed(w, *[ls(1 + i * 0.1, 'down') for i in range(30)]))
        self.assertIsNotNone(feed(w, ls(5, 'down')))

    def test_limits_are_per_key(self):
        self.assertIsNone(feed(opened(), ls(1, 'mouse_left'), ls(2, 'mouse_left'), ls(3, 'escape'), ls(4, 'down')))
        self.assertIsNotNone(feed(opened(), ls(1, 'mouse_left'), ls(2, 'mouse_left'), ls(3, 'mouse_left')))

    def test_down_limit_comes_from_the_card_not_the_begin_detail(self):
        w = opened(detail={'max_down': 30, 'verify_only': False}, card_down=0)
        self.assertIsNotNone(feed(w, ls(1, 'down')))                              # 카드 0이면 begin이 30이라 해도 위반
        w = opened(detail={'max_down': 0, 'verify_only': False}, card_down=3)
        self.assertIsNone(feed(w, ls(1, 'down'), ls(1.1, 'down'), ls(1.2, 'down')))   # begin이 0이라 해도 카드 3이면 3회
        self.assertIsNotNone(feed(w, ls(1.3, 'down')))
        self.assertEqual(w.load_save_limits['down'], 3)
        w = opened(detail={'max_down': 100, 'verify_only': False}, card_down=3)   # begin이 카드보다 커도 한도는 카드
        self.assertIsNone(feed(w, ls(1, 'down'), ls(1.1, 'down'), ls(1.2, 'down')))
        self.assertIsNotNone(feed(w, ls(1.3, 'down')))

    def test_begin_detail_max_down_is_ignored_even_when_malformed_or_missing(self):
        for detail in ({'verify_only': True}, {'max_down': '3'}, {'max_down': None}, {'max_down': -1}, '', [], {}):
            self.assertIsNone(feed(opened(detail=detail, card_down=2), ls(1, 'down'), ls(1.1, 'down')), detail)
            self.assertIsNotNone(feed(opened(detail=detail, card_down=0), ls(1, 'down')), detail)

    def test_bad_card_value_counts_as_zero(self):
        for value in ('3', 3.0, None, True, -1, [], {}):
            self.assertIsNotNone(feed(opened(card_down=value), ls(1, 'down')), value)

    def test_card_read_failure_blocks_down(self):
        def broken(game):
            raise OSError('카드를 못 읽음')
        self.assertIsNotNone(feed(opened(Watch(max_down_for=broken)), ls(1, 'down')))
        self.assertIsNone(feed(opened(Watch(max_down_for=broken)), ls(1, 'mouse_left')))      # 클릭은 그대로

    def test_card_is_chosen_by_session_start_game_and_defaults_to_cyberpunk(self):
        asked = []
        w = Watch(max_down_for=lambda game: asked.append(game) or 1)
        self.assertIsNone(feed(w, ev(0, 'session_start', game='arena', input='os', started_utc='x'), ls_begin(1)))
        self.assertEqual(asked, ['arena'])
        w = Watch(max_down_for=lambda game: asked.append(game) or 1)
        feed(w, ls_begin(1))
        self.assertEqual(asked[-1], 'cyberpunk2077')
        w = Watch(max_down_for=lambda game: asked.append(game) or 1)
        feed(w, ev(0, 'session_start', input='os', started_utc='x'), ls_begin(1))      # game이 없으면 카드를 못 정한다
        self.assertIsNone(asked[-1])

    def test_escape_only_when_verify_only(self):
        w = opened(detail={'max_down': 3, 'verify_only': True})
        self.assertIsNone(feed(w, ls(1, 'escape')))
        self.assertIsNotNone(feed(w, ls(2, 'escape')))                            # verify_only여도 1회
        for detail in ({'max_down': 3, 'verify_only': False}, {'max_down': 3}, {'max_down': 3, 'verify_only': 1},
                       {'max_down': 3, 'verify_only': 'true'}, '', [], {}):
            self.assertIsNotNone(feed(opened(detail=detail), ls(1, 'escape')), detail)

    def test_begin_without_detail_blocks_escape_but_not_clicks_or_card_downs(self):
        w = card_watch(2)
        self.assertIsNone(feed(w, ev(0.1, 'load_save_step', phase='P0', action='begin')))
        self.assertIsNone(feed(w, ls_point(1), ls(2, 'mouse_left'), ls(3, 'mouse_left'), ls(3.5, 'down'), ls(3.6, 'down')))
        self.assertIsNotNone(feed(w, ls(4, 'mouse_left')))
        w = card_watch(2)
        feed(w, ev(0.1, 'load_save_step', phase='P0', action='begin'))
        self.assertIsNotNone(feed(w, ls(1, 'escape')))
        self.assertIsNotNone(feed(Watch(max_down_for=lambda game: 0), ls_begin(0.1), ls(1, 'down')))

    def test_limits_follow_the_first_begin_of_an_open_window(self):
        w = opened(detail={'max_down': 0, 'verify_only': False}, card_down=1)
        self.assertIsNone(feed(w, ls_begin(2, {'max_down': 30, 'verify_only': True})))
        self.assertIsNone(feed(w, ls(3, 'down')))
        self.assertIsNotNone(feed(w, ls(3.1, 'down')))                            # 카드 한도 1
        self.assertIsNotNone(feed(w, ls(4, 'escape')))                            # 처음 begin의 verify_only 거짓


class CardMaxDownTest(unittest.TestCase):
    """감시기가 카드 파일에서 직접 읽는 max_down. 읽기 실패·키 없음·정수 아님·음수는 0."""

    def card(self, games_dir, game, text):
        d = games_dir / game
        d.mkdir(parents=True)
        (d / 'gamecard.json').write_text(text, encoding='utf-8')

    def test_reads_the_save_load_clause_and_falls_back_to_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            games = Path(tmp) / 'games'
            self.card(games, 'g_ok', json.dumps({'save_load': {'max_down': 5}}))
            self.card(games, 'g_zero', json.dumps({'save_load': {'max_down': 0}}))
            self.card(games, 'g_nokey', json.dumps({'save_load': {}}))
            self.card(games, 'g_noclause', json.dumps({'x': 1}))
            self.card(games, 'g_null', json.dumps({'save_load': None}))
            self.card(games, 'g_str', json.dumps({'save_load': {'max_down': '5'}}))
            self.card(games, 'g_float', json.dumps({'save_load': {'max_down': 5.0}}))
            self.card(games, 'g_bool', json.dumps({'save_load': {'max_down': True}}))
            self.card(games, 'g_neg', json.dumps({'save_load': {'max_down': -2}}))
            self.card(games, 'g_broken', '{not json')
            with mock.patch.object(wd, 'QA_DIR', Path(tmp)):
                self.assertEqual(wd.card_max_down('g_ok'), 5)
                self.assertEqual(wd.card_max_down('g_zero'), 0)
                for game in ('g_nokey', 'g_noclause', 'g_null', 'g_str', 'g_float', 'g_bool', 'g_neg', 'g_broken', 'g_missing'):
                    self.assertEqual(wd.card_max_down(game), 0, game)
                for game in (None, 3, '', '../g_ok', 'g_ok/..', 'g ok'):
                    self.assertEqual(wd.card_max_down(game), 0, game)

    def test_real_cyberpunk_card_value_is_what_the_watchdog_reads(self):
        card = json.loads((Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json')
                          .read_text(encoding='utf-8'))
        self.assertEqual(wd.card_max_down('cyberpunk2077'), card['save_load']['max_down'])

    def test_real_cyberpunk_card_allows_exactly_thirty_downs_inside_the_window(self):
        self.assertEqual(wd.card_max_down('cyberpunk2077'), 30)                    # 사용자 12-07 허용
        w = Watch()                                                               # 기본 Watch는 진짜 카드 파일을 읽는다
        self.assertIsNone(feed(w, ls_begin(0.1), *[ls(1 + i * 0.1, 'down') for i in range(30)]))
        self.assertEqual(w.load_save_limits['down'], 30)
        self.assertEqual(w.load_save_counts['down'], 30)
        self.assertIsNotNone(feed(w, ls(5, 'down')))                              # 31번째는 위반

    def test_real_cyberpunk_card_still_rejects_other_scroll_inputs_and_downs_outside_the_window(self):
        for key in ('pagedown', 'page_down', 'wheel', 'mouse_wheel', 'scroll', 'pageup', 'up', 'end'):
            with self.subTest(key=key):
                self.assertIsNotNone(feed(opened(Watch()), ls(1, key)))
        for kind in ('hold', 'release', 'scroll', 'wheel'):
            with self.subTest(kind=kind):
                self.assertIsNotNone(feed(opened(Watch()), ls(1, 'down', kind)))   # tap이 아닌 down 종류는 위반
        self.assertIsNotNone(feed(Watch(), ls(1, 'down')))                        # begin 전
        w = opened(Watch())
        self.assertIsNone(feed(w, ls(1, 'down'), ls_end(2)))
        self.assertIsNotNone(feed(w, ls(3, 'down')))                              # end 뒤
        self.assertIsNotNone(feed(opened(Watch()), intent(1, 'down')))             # load_save 태그가 없는 down은 허용 목록 밖

    def test_default_watch_reads_the_real_card_and_blocks_down_when_it_is_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            games = Path(tmp) / 'games'
            self.card(games, 'cyberpunk2077', json.dumps({'save_load': {'max_down': 0}}))
            with mock.patch.object(wd, 'QA_DIR', Path(tmp)):
                self.assertIsNotNone(feed(Watch(), ls_begin(0.1, {'max_down': 30, 'verify_only': True}), ls(1, 'down')))
                self.card(games, 'g2', json.dumps({'save_load': {'max_down': 2}}))
                w = Watch()
                self.assertIsNone(feed(w, ev(0, 'session_start', game='g2', input='os', started_utc='x'), ls_begin(0.1),
                                       ls(1, 'down'), ls(1.1, 'down')))
                self.assertIsNotNone(feed(w, ls(1.2, 'down')))

    def test_second_window_after_end_violates_once_per_session(self):
        w = opened()
        self.assertIsNone(feed(w, ls(1, 'mouse_left'), ls(2, 'mouse_left'), ls_end(3)))
        self.assertIn('세션당 1회', feed(w, ls_begin(4)))
        self.assertFalse(w.load_save_open)                                        # 두 번째 창은 열리지 않는다
        self.assertIsNotNone(feed(w, ls(5, 'mouse_left')))

    def test_second_window_violates_even_after_a_window_with_no_inputs(self):
        w = opened()
        self.assertIsNone(feed(w, ls_end(1)))
        self.assertIsNotNone(feed(w, ls_begin(2)))

    def test_end_without_begin_does_not_use_up_the_one_window(self):
        w = Watch()
        self.assertIsNone(feed(w, ls_end(0.5), ls_begin(1), ls(2, 'mouse_left'), ls_end(3)))
        self.assertIsNotNone(feed(w, ls_begin(4)))

    def test_second_begin_in_open_window_does_not_reset_counts(self):
        w = opened()
        self.assertIsNone(feed(w, ls(1, 'mouse_left'), ls(2, 'mouse_left'), ls_begin(3)))
        self.assertIsNotNone(feed(w, ls(4, 'mouse_left')))

    def test_non_begin_step_does_not_open(self):
        w = Watch()
        self.assertIsNone(feed(w, ev(1, 'load_save_step', phase='P1', action='click', detail='')))
        self.assertIsNotNone(feed(w, ls(2, 'mouse_left')))

    def test_end_without_begin_is_ignored(self):
        w = Watch()
        self.assertIsNone(feed(w, ls_end(1)))
        self.assertFalse(w.load_save_open)
        self.assertIsNotNone(feed(w, ls(2, 'mouse_left')))

    def test_window_left_open_stays_valid_until_the_end(self):
        w = opened()
        self.assertIsNone(feed(w, ls(1, 'mouse_left'), ev(60, 'frame'), ls(100, 'mouse_left')))
        self.assertTrue(w.load_save_open)
        self.assertIsNotNone(feed(w, ls(101, 'mouse_left')))
        self.assertIsNone(feed(opened(), ev(5, 'session_end')))

    def test_window_does_not_loosen_other_tags(self):
        w = opened()
        self.assertIsNotNone(feed(w, intent(1, 'down')))                          # 태그 없는 down
        self.assertIsNotNone(feed(opened(), intent(1, 'down', tag='macro')))
        self.assertIsNotNone(feed(opened(), intent(1, 'x')))
        self.assertIsNotNone(feed(opened(), intent(1, 'mouse_left', tag='fire')))      # 전투 밖 발사
        self.assertIsNotNone(feed(opened(), intent(1, 'enter', tag='macro')))


class NoWindowUnchangedTest(unittest.TestCase):
    """창이 한 번도 없으면 변경 전과 같은 입력이 같은 결과를 낸다(load_save_end만 있는 timeline도 같다)."""

    def timelines(self):
        return [
            [intent(1, 'down')],
            [intent(1, 'down', tag='macro')],
            [intent(1, 'escape', tag='macro'), intent(2, 'mouse_left', tag='macro')],
            [intent(1, 'enter', tag='macro')],
            [intent(1, 'mouse_left', tag='fire')],
            [intent(1, 'x')],
            [ev(0, 'belief_change', **{'from': 'unknown', 'to': 'gameplay'}), ev(1, 'combat_start'), intent(2, 'x'),
             intent(3, 'c'), intent(4, 'mouse_left', tag='fire'), intent(5, 'w', 'hold')],
            [ev(0, 'belief_change', **{'from': 'unknown', 'to': 'gameplay'}), intent(1, 'c', tag='crouch')],
            [ev(1, 'belief_change', **{'from': 'dying', 'to': 'gameplay'})],
            [ev(1, 'intent', kind='point', key=None, x=0.1, y=0.1, tag='macro'), intent(2, 'escape')],
        ]

    def run_all(self, prefix):
        out = []
        for events in self.timelines():
            w = Watch()
            why = feed(w, *prefix, *events)
            out.append((why, w.summary(), w.combat, w.belief))
        return out

    def test_same_results_with_and_without_a_stray_end(self):
        self.assertEqual(self.run_all([]), self.run_all([ls_end(0.01)]))

    def test_pinned_results(self):
        results = [r[0] for r in self.run_all([])]
        self.assertEqual(results[0], "허용 목록에 없는 키 intent {'key': 'down', 'kind': 'tap', 'tag': ''}")
        self.assertEqual(results[1], "허용 목록에 없는 키 intent {'key': 'down', 'kind': 'tap', 'tag': 'macro'}")
        self.assertIsNone(results[2])
        self.assertIsNotNone(results[3])
        self.assertIsNotNone(results[4])
        self.assertIsNotNone(results[5])
        self.assertIsNone(results[6])           # 전투 중 x·c·발사·w는 모두 허용
        self.assertIsNone(results[7])
        self.assertIsNotNone(results[8])
        self.assertIsNone(results[9])

    def test_state_untouched_without_window(self):
        w = fighting()
        feed(w, intent(2, 'x'))
        self.assertFalse(w.load_save_open)
        self.assertEqual(w.load_save_counts, {'mouse_left': 0, 'escape': 0, 'down': 0})


if __name__ == '__main__':
    unittest.main()
