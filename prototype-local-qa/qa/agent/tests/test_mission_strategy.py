"""mission_strategy 시험: 사망 2번 뒤 묻기, 답 적용·규칙 대안, 목표가 바뀐 사망의 되돌림, 실제 사이버펑크 카드의 덮은 값.
카드는 실제 카드에 전략 절을 넣은 것, 모델·프레임은 가짜, 사건은 실제 TimelineBus 구독으로 받는다.
시험: python -m unittest agent.tests.test_mission_strategy"""
import copy
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from agent.contracts import EVENT_KINDS, Belief, Frame
from agent.runtime import mission_breakaway, mission_retreat
from agent.runtime.mission_strategy import build_strategy, strategy_clause
from agent.slm import strategy
from agent.timeline.bus import TimelineBus
from agent.world.gamecard import CardError, GameCard

GAMES = Path(__file__).resolve().parents[2] / 'games'
S = 1_000_000_000
OPTIONS = {
    'breakthrough': {'describe': 'sprint along the route past the enemies', 'overlay': {'retreat': {
        'max_retreats': 1, 'breakaway': {'near_m': 150, 'max_per_combat': 3, 'gap_ms': 10000, 'hp_hits': 1}}}},
    'stand_fight': {'describe': 'back off at most once and keep fighting', 'overlay': {
        'retreat': {'max_retreats': 1, 'breakaway': None}}},
    'keep_distance': {'describe': 'back off first, then fight from range', 'overlay': {
        'retreat': {'max_retreats': 5, 'breakaway': None}}},
}
CLAUSE = {'enabled': True, 'options': OPTIONS}


def make_card(section=CLAUSE):
    base = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
    data = copy.deepcopy(base.data)
    data['mission'].pop('strategy', None)
    if section is not None:
        data['mission']['strategy'] = copy.deepcopy(section)
    return GameCard.from_dict(data, base.base_dir)


class FakeModel:
    def __init__(self, answer='keep_distance', gate=None, delay=0.0):
        self.answer = answer
        self.gate = gate                    # Event: 서기 전까지 답하지 않는다
        self.delay = delay
        self.images = []

    def ask(self, system, text, schema, image=None):
        self.images.append(image)
        time.sleep(self.delay)
        if self.gate is not None:
            self.gate.wait(10)
        return {'strategy': self.answer, 'reason': ''}


class Frames:
    def __init__(self):
        self.n = 0

    def latest(self):
        self.n += 1
        return Frame(self.n, 0, f'frame{self.n}')


class Rig:
    def __init__(self, test, card, model=None):
        self.now = S
        self.card = card
        self.said = []
        self.bus = TimelineBus('t', clock=lambda: self.now)
        self.runner = build_strategy(card, self.bus.subscribe, model, self.emit)
        test.addCleanup(self.runner.stop)
        self.model = model
        self.services = {'card': card}
        self.objective('quest:1')

    def emit(self, src, kind, data):
        if src == 'strategy':
            self.said.append((kind, data))

    def objective(self, oid):
        self.bus.emit('mission', 'objective_start', {'id': oid, 'type': 'quest', 'text': oid})

    def tick(self, cls, seconds=0.1):
        self.now += int(seconds * S)
        self.runner.update({'belief': Belief(cls, cls, 0, 1, 1.0)}, self.now, None, self.services)

    def belief(self, cls):
        self.bus.emit('world', 'belief_change', {'state_class': cls})

    def die(self):
        """gameplay 한 틱 뒤 사망 사건. 사망 화면의 틱은 부르는 쪽이 돈다."""
        self.belief('gameplay')
        self.tick('gameplay')
        self.now += 10 * S
        self.belief('dead')

    def die_twice(self):
        self.die()
        self.tick('dead')
        self.die()
        self.tick('dead')

    def wait_model(self):
        end = time.monotonic() + 5
        while self.runner._advisor.busy():
            if time.monotonic() > end:
                raise AssertionError('advisor stays busy')
            time.sleep(0.005)

    def choices(self):
        return [data for kind, data in self.said if kind == 'strategy_choice']


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.card = make_card()

    def test_asks_only_after_second_death_on_dead_screen_once(self):
        rig = Rig(self, self.card, FakeModel())
        rig.die()
        rig.tick('dead')
        rig.tick('menu')
        rig.belief('gameplay')
        rig.tick('gameplay')
        rig.wait_model()
        self.assertEqual(rig.model.images, [])
        rig.belief('dead')
        rig.tick('gameplay')                # 사망 사건이 믿음보다 먼저 온 틱
        rig.tick('loading')
        rig.wait_model()
        self.assertEqual(rig.model.images, [])
        for cls in ('dead', 'dead', 'menu', 'loading'):
            rig.tick(cls)
            rig.wait_model()
        self.assertEqual(len(rig.model.images), 1)
        self.assertIs(rig.services['card'], self.card)
        self.assertEqual(rig.said, [])

    def test_menu_screen_asks(self):
        rig = Rig(self, self.card, FakeModel())
        rig.die()
        rig.tick('dead')
        rig.die()
        rig.tick('menu')
        rig.wait_model()
        self.assertEqual(len(rig.model.images), 1)

    def test_model_answer_applies_on_first_gameplay_tick(self):
        rig = Rig(self, self.card, FakeModel('keep_distance'))
        rig.die_twice()
        rig.wait_model()
        self.assertIs(rig.services['card'], self.card)
        rig.tick('gameplay')
        rig.tick('gameplay')
        self.assertEqual(rig.services['card'].mission()['retreat']['max_retreats'], 5)
        [choice] = rig.choices()
        self.assertEqual({k: choice[k] for k in ('objective', 'candidates', 'chosen', 'by', 'why')},
                         {'objective': 'quest:1', 'candidates': list(OPTIONS), 'chosen': 'keep_distance', 'by': 'model',
                          'why': 'ok'})
        self.assertEqual(rig.runner.stats(), {'current': 'keep_distance', 'choices': 1, 'by_model': 1, 'options': list(OPTIONS)})

    def test_out_of_vocabulary_falls_back_to_first_candidate(self):
        rig = Rig(self, self.card, FakeModel('fly'))
        rig.die_twice()
        rig.wait_model()
        rig.tick('gameplay')
        [choice] = rig.choices()
        self.assertEqual((choice['chosen'], choice['by'], choice['why']), ('breakthrough', 'fallback', 'rejected'))
        self.assertEqual(rig.runner.stats(), {'current': 'breakthrough', 'choices': 1, 'by_model': 0, 'options': list(OPTIONS)})

    def test_answer_past_deadline_falls_back(self):
        rig = Rig(self, make_card({**CLAUSE, 'deadline_ms': 1}), FakeModel(delay=0.02))
        rig.die_twice()
        rig.wait_model()
        rig.tick('gameplay')
        [choice] = rig.choices()
        self.assertEqual((choice['by'], choice['why']), ('fallback', 'deadline'))

    def test_slow_model_never_blocks_and_late_answer_is_ignored(self):
        release = threading.Event()
        self.addCleanup(release.set)
        rig = Rig(self, self.card, FakeModel('keep_distance', gate=release))
        started = time.monotonic()
        rig.die_twice()
        rig.tick('gameplay')
        self.assertLess(time.monotonic() - started, 2.0)
        [choice] = rig.choices()
        self.assertEqual((choice['chosen'], choice['by'], choice['why']), ('breakthrough', 'fallback', 'not_ready'))
        chosen = rig.services['card']
        release.set()
        rig.wait_model()
        rig.tick('gameplay')
        self.assertEqual(len(rig.choices()), 1)
        self.assertIs(rig.services['card'], chosen)
        rig.model.answer = 'stand_fight'            # 다음 질문은 앞 질문의 늦은 답을 건너뛰고 제 답을 쓴다
        rig.die_twice()
        rig.wait_model()
        rig.tick('gameplay')
        self.assertEqual((rig.choices()[1]['chosen'], rig.choices()[1]['by']), ('stand_fight', 'model'))

    def test_without_model(self):
        rig = Rig(self, self.card)
        rig.die_twice()
        self.assertEqual(rig.said, [])
        rig.tick('gameplay')
        [choice] = rig.choices()
        self.assertEqual((choice['chosen'], choice['by'], choice['why']), ('breakthrough', 'fallback', 'no_model'))
        self.assertEqual(rig.services['card'].mission()['retreat']['max_retreats'], 1)

    def test_death_at_new_objective_restores_card(self):
        rig = Rig(self, self.card)
        rig.die_twice()
        rig.tick('gameplay')
        rig.objective('quest:2')
        rig.tick('gameplay')
        self.assertIsNot(rig.services['card'], self.card)
        rig.die()
        rig.tick('dead')
        self.assertIs(rig.services['card'], self.card)
        self.assertEqual(rig.said[-1], ('strategy_reset', {'objective': 'quest:2', 'from': 'breakthrough'}))
        self.assertEqual(rig.runner.stats()['current'], strategy.KEEP)

    def test_image_is_oldest_kept_gameplay_frame(self):
        rig = Rig(self, self.card, FakeModel())
        frames = Frames()
        rig.services['frame_source'] = frames
        rig.die()
        rig.tick('dead')
        rig.belief('gameplay')
        for _ in range(12):
            rig.tick('gameplay', 0.5)       # 1초에 한 장: 6장을 읽고 마지막 4장을 쥔다
        rig.belief('dead')
        rig.tick('dead')
        rig.wait_model()
        self.assertEqual(rig.model.images, [f'frame{frames.n - 3}'])

    def test_frames_of_the_previous_life_are_dropped(self):
        rig = Rig(self, self.card, FakeModel())
        frames = Frames()
        rig.services['frame_source'] = frames
        rig.die()
        rig.tick('dead')
        rig.die()                           # 둘째 목숨은 gameplay 한 틱뿐
        rig.tick('dead')
        rig.wait_model()
        self.assertEqual(rig.model.images, [f'frame{frames.n}'])

    def test_no_frame_source_means_no_image(self):
        rig = Rig(self, self.card, FakeModel())
        rig.die_twice()
        rig.wait_model()
        self.assertEqual(rig.model.images, [None])


class CardTests(unittest.TestCase):
    def test_overlay_cards_are_seen_by_the_readers(self):
        card = make_card()
        rig = Rig(self, card)
        cards = rig.runner._cards
        self.assertEqual(list(cards), list(OPTIONS))

        def read(c):
            ctx = SimpleNamespace(services={'card': c})
            return mission_retreat._spec(ctx), mission_breakaway._config_values(ctx)

        retreat, breakaway = read(cards['breakthrough'])
        self.assertEqual(retreat['max_retreats'], 1)
        self.assertEqual([breakaway[k] for k in ('near_m', 'max_per_combat', 'gap_ms', 'hp_hits')], [150, 3, 10000, 1])
        retreat, breakaway = read(cards['stand_fight'])
        self.assertEqual((retreat['max_retreats'], breakaway), (1, None))
        retreat, breakaway = read(cards['keep_distance'])
        self.assertEqual((retreat['max_retreats'], breakaway), (5, None))
        retreat, breakaway = read(card)                     # 원래 카드는 그대로다
        self.assertEqual((retreat['max_retreats'], breakaway['near_m']), (3, 80))
        self.assertEqual(cards['keep_distance'].base_dir, card.base_dir)

    def test_clause_is_used_only_when_enabled_and_valid(self):
        self.assertEqual(strategy_clause(make_card()), CLAUSE)
        bad = {'enabled': True, 'options': {**OPTIONS, 'stand_fight': {'describe': 'x', 'overlay': {'stealth': {'deaths': 0}}}}}
        plain = make_card(None)
        invalid = GameCard({**plain.data, 'mission': {**plain.data['mission'], 'strategy': bad}}, plain.base_dir)   # 로더 검사를 거치지 않는다
        for card in (plain, make_card({}), make_card({**CLAUSE, 'enabled': False}), make_card({'options': OPTIONS}), invalid):
            section = card.data['mission'].get('strategy')
            self.assertIsNone(strategy_clause(card), section)
            subscribe = mock.Mock()
            self.assertIsNone(build_strategy(card, subscribe, FakeModel(), mock.Mock()))
            subscribe.assert_not_called()

    def test_options_that_fail_card_validation_are_dropped(self):
        card = make_card()
        real = GameCard.from_dict

        def refuse_five(d, base_dir=None):
            if d['mission']['retreat']['max_retreats'] == 5:
                raise CardError(['x'])
            return real(d, base_dir)

        with mock.patch.object(GameCard, 'from_dict', side_effect=refuse_five):
            rig = Rig(self, card)
        self.assertEqual(list(rig.runner._cards), ['breakthrough', 'stand_fight'])
        with mock.patch.object(GameCard, 'from_dict', side_effect=CardError(['x'])):
            self.assertIsNone(build_strategy(card, mock.Mock(), None, mock.Mock()))

    def test_subscribed_kinds_exist(self):
        self.assertLessEqual(strategy.LIFE_KINDS, EVENT_KINDS)


if __name__ == '__main__':
    unittest.main()
