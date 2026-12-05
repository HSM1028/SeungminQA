import unittest

from agent.spikes.input_watchdog import Watch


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


def down(sec):
    return ev(sec, 'input_sent', key='mouse_right', down=True)


def up(sec):
    return ev(sec, 'input_sent', key='mouse_right', down=False)


class AdsTest(unittest.TestCase):
    def test_hold_in_combat_allowed_and_timed(self):
        w = fighting()
        self.assertIsNone(feed(w, intent(2, 'mouse_right', 'hold'), down(2), up(4)))
        self.assertAlmostEqual(w.ads_total_ns / 1e9, 2.0)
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

    def test_other_digits_always_violate(self):
        self.assertIsNotNone(feed(fighting(), intent(2, '4')))

    def test_dying_to_gameplay_violates(self):
        self.assertIsNotNone(feed(Watch(), ev(1, 'belief_change', **{'from': 'dying', 'to': 'gameplay'})))


if __name__ == '__main__':
    unittest.main()
