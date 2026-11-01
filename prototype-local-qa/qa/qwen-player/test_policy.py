import unittest
from policy import validate, strict_json

class PolicyTests(unittest.TestCase):
    def action(self,**changes):
        a=dict(kind='keys',keys=['w','shift'],target="",dx=0,dy=0,duration_ms=300,stage='exploration',reason='Visible corridor ahead')
        a.update(changes); return a
    def test_bounded_compound_movement(self): self.assertEqual(validate(self.action())['keys'],['w','shift'])
    def test_os_shortcuts_and_interact_e_rejected(self):
        for key in ['alt','win','e','f4','ctrl+w']:
            with self.subTest(key=key),self.assertRaises(ValueError): validate(self.action(keys=[key]))
    def test_action_duration_and_bool_rejected(self):
        for ms in [0,501,True,100.5]:
            with self.subTest(ms=ms),self.assertRaises(ValueError): validate(self.action(duration_ms=ms))
    def test_duplicate_fields_rejected(self):
        with self.assertRaises(ValueError): strict_json('{"kind":"wait","kind":"click"}')
    def test_nan_rejected(self):
        with self.assertRaises(ValueError): strict_json('{"x":NaN}')
        with self.assertRaises(ValueError): validate(self.action(dx=float('nan')))
    def test_unknown_fields_rejected(self):
        with self.assertRaises(ValueError): validate(self.action(shell='cmd.exe'))
    def test_click_cannot_hold_keys_or_look(self):
        with self.assertRaises(ValueError): validate(self.action(kind='click'))
        with self.assertRaises(ValueError): validate(self.action(kind='click',keys=[],dx=20))
    def test_click_point_must_be_inside_frame(self):
        with self.assertRaises(ValueError): validate(self.action(kind='click',keys=[],target='unknown'))
    def test_opposite_keys_rejected(self):
        with self.assertRaises(ValueError): validate(self.action(keys=['w','s']))
    def test_unsupported_ui_chords_rejected(self):
        with self.assertRaises(ValueError): validate(self.action(keys=['ctrl','escape']))

if __name__=='__main__': unittest.main()
