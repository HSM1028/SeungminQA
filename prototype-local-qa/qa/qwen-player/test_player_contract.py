import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import player
from policy import from_model


class ModelContractTests(unittest.TestCase):
    def decision(self, **changes):
        a = dict(reason='Visible corridor', stage='exploration', action='forward',
                 dx=0, dy=0, duration_ms=200)
        a.update(changes)
        return json.dumps(a)

    def test_semantic_movement_has_single_fixed_mapping(self):
        self.assertEqual(from_model(self.decision())['keys'], ['w'])
        self.assertEqual(from_model(self.decision(action='run_forward'))['keys'], ['shift', 'w'])

    def test_model_cannot_override_keys_or_mix_click_and_movement(self):
        for changes in [dict(keys=['alt', 'f4']), dict(target='T0'), dict(dx=50), dict(action='shell')]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                from_model(self.decision(**changes))

    def test_click_requires_observed_target_and_scope(self):
        words = [dict(id='T0', text='HOST', x=10, y=10, width=80, height=20),
                 dict(id='T1', text='Quit', x=100, y=10, width=80, height=20),
                 dict(id='T2', text='REST', x=200, y=10, width=80, height=20)]
        self.assertEqual(player.ground_click({'target':'T0'}, words)['text'], 'HOST')
        for target in ['T1', 'T2', 'T9']:
            with self.subTest(target=target), self.assertRaises(ValueError):
                player.ground_click({'target':target}, words)

    def test_click_choice_maps_exact_id_without_free_text_target(self):
        result=from_model(self.decision(action='click_T12'))
        self.assertEqual((result['kind'],result['target']),('click','T12'))
        for action in ['click','click_T12 explanation','click_T']:
            with self.subTest(action=action), self.assertRaises(ValueError):
                from_model(self.decision(action=action))

    def test_scene_change_and_resize_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            before, after = Path(tmp)/'before.png', Path(tmp)/'after.png'
            Image.new('RGB', (100, 100), 'black').save(before)
            Image.new('RGB', (100, 100), 'white').save(after)
            self.assertGreater(player.scene_delta(before, after, {'kind':'keys'}), 30)
            Image.new('RGB', (90, 100), 'white').save(after)
            with self.assertRaises(RuntimeError): player.scene_delta(before, after, {'kind':'keys'})

    def test_pending_model_response_cannot_delay_stop(self):
        class Backend:
            def stopped(self): return True
        # Simulate an in-flight slow inference. Cancellation must win without waiting for it.
        with tempfile.TemporaryDirectory() as tmp, patch.object(player, 'model_request', side_effect=lambda *args: time.sleep(.5)):
            began = time.monotonic()
            with self.assertRaises(InterruptedError):
                player.ask(Path(tmp), None, 'local', [], [], Backend(), None, began + 10)
            self.assertLess(time.monotonic() - began, .3)


if __name__ == '__main__': unittest.main()
