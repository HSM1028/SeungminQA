import json
import unittest
from pathlib import Path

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


if __name__ == '__main__':
    unittest.main()
