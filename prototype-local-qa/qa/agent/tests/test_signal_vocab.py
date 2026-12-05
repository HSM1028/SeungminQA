"""표준 신호 이름 표와 옛 이름 별칭 시험(D60 단위 A). 별칭은 읽기에만 있고 관측 신호를 바꾸지 않는다(동작 변화 0).
시험: python -m unittest agent.tests.test_signal_vocab"""
import unittest
from pathlib import Path

import numpy as np

from agent.contracts import SELF_MOTION, Frame
from agent.perception import (ammo_hud, combat_hud, enemy_marker, freespace, hit_direction, hp_number, minimap_route, prompt_cue,
                              prompt_hud, quest_marker, skill_hud, stance, vocab, weapon_hud)
from agent.perception.fast import FastPerception
from agent.world.gamecard import GameCard

CARD = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'


def card_signals(card, image):
    """사이버펑크 카드의 빠른 지각 생산자가 한 프레임에 내는 신호를 모두 모은다."""
    base = card.base_dir
    fns = [quest_marker.make_signals(card.quest_marker()),
           combat_hud.make_signals(card.combat_hud(), base_dir=base),
           enemy_marker.make_signals(card.enemy_marker()),
           prompt_cue.make_signals(card.prompt_cue(), base),
           combat_hud.make_signals(card.talk_sub(), name='talk_sub'),
           prompt_cue.make_signals(card.talk_cue(), base, name='talk_cue'),
           combat_hud.make_signals(card.hp_bar(), name='hp_bar'),
           prompt_cue.make_signals(card.burn_cue(), base, name='burn_cue'),
           hp_number.make_signals(card.hp_number(), base),
           stance.make_signals(card.stance()),
           hit_direction.make_signals(card.hit_direction()),
           ammo_hud.make_signals(card.ammo(), base),
           prompt_hud.make_signals(card.prompt_hud(), base),
           skill_hud.make_signals(card.skill_hud()),
           weapon_hud.make_signals(card.weapon_hud(), base, lambda _image: False),
           minimap_route.make_signals(card.minimap_route())]
    out = {}
    for fn in fns:
        out.update(fn(image))
    return out


class Source:
    def __init__(self, image):
        self.frame = Frame(1, 1, image)

    def latest(self):
        return self.frame


class Classifier:
    def predict(self, image, signals):
        return 'gameplay', 1.0


def observe(extra):
    got = []
    p = FastPerception(Source(np.zeros((90, 160, 3), np.uint8)), Classifier(), got.append, clock=lambda: 1,
                       extra_signals=extra)
    p.step()
    return got[0].signals


class TableTest(unittest.TestCase):
    def test_legacy_names_are_unique_and_never_standard(self):
        olds = [s.legacy for s in vocab.SIGNALS.values() if s.legacy is not None]
        self.assertEqual(len(olds), len(set(olds)))
        self.assertFalse(set(olds) & set(vocab.SIGNALS))

    def test_canonical_and_legacy_round_trip(self):
        for old, std in vocab.LEGACY.items():
            self.assertEqual(vocab.canonical(old), std)
            self.assertEqual(vocab.legacy_name(std), old)
        self.assertEqual(vocab.canonical('hp'), 'hp')
        self.assertEqual(vocab.legacy_name('unknown_key'), 'unknown_key')

    def test_self_motion_name(self):
        self.assertIn(SELF_MOTION, vocab.SIGNALS)


class ReadTest(unittest.TestCase):
    def test_old_producer_read_by_either_name(self):
        sig = {'enemy_yaw': 3.0, 'marker_seen': False}
        self.assertEqual(vocab.read(sig, 'target_yaw'), 3.0)
        self.assertEqual(vocab.read(sig, 'enemy_yaw'), 3.0)
        self.assertIs(vocab.read(sig, 'objective_seen', True), False)

    def test_legacy_name_never_reads_a_standard_key(self):
        sig = {'target_yaw': -2.0, 'target_seen': True}
        self.assertEqual(vocab.read(sig, 'target_yaw'), -2.0)
        self.assertIsNone(vocab.read(sig, 'enemy_yaw'))
        self.assertIs(vocab.read(dict(sig, enemy_seen=False), 'enemy_seen'), False)

    def test_standard_key_wins_and_none_is_a_value(self):
        self.assertIsNone(vocab.read({'target_yaw': None, 'enemy_yaw': 1.0}, 'target_yaw', 9.0))
        self.assertEqual(vocab.read({}, 'target_yaw', 9.0), 9.0)


class CardTest(unittest.TestCase):
    def test_every_cyberpunk_signal_is_in_table(self):
        card = GameCard.load(CARD)
        rng = np.random.default_rng(0)
        for image in (np.zeros((720, 1280, 3), np.uint8), rng.integers(0, 256, (720, 1280, 3), np.uint8)):
            sig = card_signals(card, image)
            self.assertEqual(sorted(set(sig) - set(vocab.SIGNALS) - set(vocab.LEGACY)), [])   # 표에 없는 신호 0
            for old, std in vocab.LEGACY.items():
                if old in sig:
                    self.assertEqual(vocab.read(sig, std), sig[old])   # 옛 생산자를 표준 이름으로 읽는다

    def test_freespace_signals_are_in_table(self):
        card = GameCard.load(CARD.parents[1] / 'arena' / 'gamecard.json')
        sig = freespace.make_signals(card.data)(np.zeros((720, 1280, 3), np.uint8))
        self.assertIn('landmarks', sig)
        self.assertEqual(sorted(set(sig) - set(vocab.SIGNALS)), [])

    def test_standard_only_producer_does_not_leak_into_legacy_keys(self):
        got = observe([lambda _i: {'target_seen': True}])
        self.assertNotIn('enemy_seen', got)

    def test_frame_signals_are_all_in_table(self):
        self.assertEqual(sorted(set(observe([])) - set(vocab.SIGNALS)), [])


if __name__ == '__main__':
    unittest.main()
