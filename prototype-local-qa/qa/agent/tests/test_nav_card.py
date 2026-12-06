"""Navigator 배선의 카드·계약 단위 시험: 사건 nav_start·nav_end 등록, mission.nav 절의 검증·조회, 사이버펑크 카드의 nav 절,
다른 카드가 그대로인지."""
import copy
import json
import unittest
from pathlib import Path

from agent.contracts import CARD_KEYS, EVENT_DATA, EVENT_KINDS
from agent.perception.registry import flatten
from agent.runtime.navigator import CHOICES, MS, NavInputs, NavParams, Navigator
from agent.tests.test_gamecard import VIRTUAL_CARD
from agent.timeline.bus import TimelineBus
from agent.timeline.schema import validate_event
from agent.world.gamecard import DEFAULT_MISSION, GameCard, validate_card

GAMES = Path(__file__).resolve().parents[2] / 'games'
NAV_KINDS = ('nav_start', 'nav_end')


def nav_card(nav, controls=None):
    """mission.nav 절만 있는 카드(VIRTUAL_CARD는 controls.forward가 있다)."""
    d = copy.deepcopy(VIRTUAL_CARD)
    d['mission'] = {'nav': copy.deepcopy(nav)}
    if controls is not None:
        d['controls'] = copy.deepcopy(controls)
    return d


def keys_of(kind):
    return [k.strip() for k in EVENT_DATA[kind].split(',')]


def real_events():
    """실제 Navigator가 낸 nav_start·nav_end 사건(약속 하나가 시간 초과로 끝나고 새 약속이 시작된다)."""
    p = NavParams(priors={}, commit_ms={c: 1000.0 for c in CHOICES}, commit_min_ms=500.0)
    nav = Navigator(p, None, lambda snap, now_ns: 'k')
    events = []
    for t_ms in (0, 100, 1500):
        cmd = nav.update(NavInputs(now_ns=t_ms * MS, route_visible=True), None)
        events.extend(cmd.events)
    return events


class NavEventsTest(unittest.TestCase):
    def test_registered_in_kinds_and_data(self):
        for kind in NAV_KINDS:
            with self.subTest(kind=kind):
                self.assertIn(kind, EVENT_KINDS)
                self.assertIn(kind, EVENT_DATA)
                self.assertIsNone(validate_event({'t_ns': 1, 'src': 'nav', 'kind': kind, 'session': 's', 'data': {}}))

    def test_kind_sets_still_match(self):
        self.assertEqual(set(EVENT_DATA), set(EVENT_KINDS))

    def test_data_keys_match_what_navigator_emits(self):
        events = real_events()
        self.assertEqual({e['kind'] for e in events}, set(NAV_KINDS))
        for e in events:
            with self.subTest(kind=e['kind']):
                self.assertEqual(set(e['data']), set(keys_of(e['kind'])))

    def test_bus_does_not_drop_them(self):
        bus = TimelineBus('s')
        sub = bus.subscribe('all')
        events = real_events()
        for e in events:
            bus.emit('nav', e['kind'], e['data'])
        self.assertEqual(bus.invalid, 0)
        got = sub.drain()
        self.assertEqual([e['kind'] for e in got], [e['kind'] for e in events])
        self.assertEqual([e['data'] for e in got], [e['data'] for e in events])


class NavCheckTest(unittest.TestCase):
    def assertProblem(self, data, text):
        problems = validate_card(data)
        self.assertTrue(any(text in p for p in problems), f'{text!r} not in {problems}')

    def test_card_keys_documented(self):
        self.assertIn('mission.nav', CARD_KEYS)
        self.assertIn('nav', DEFAULT_MISSION)
        self.assertEqual(DEFAULT_MISSION['nav'], {})

    def test_empty_and_good_sections_pass(self):
        for nav in ({}, {'priors': {'wait': {'n': 1, 'mean': -0.3}}}, {'commit_ms': {'wait': 3000}, 'ucb_c': 0.5},
                    {'key': {'top_y': 0.1, 'low_y': 0.7}}):
            with self.subTest(nav=nav):
                self.assertEqual(validate_card(nav_card(nav)), [])

    def test_out_of_range_commit_ms(self):
        self.assertProblem(nav_card({'commit_ms': {'wait': 50}}), 'mission.nav.commit_ms.wait')
        self.assertProblem(nav_card({'commit_ms': {'follow_route': 700000}}), 'mission.nav.commit_ms.follow_route')

    def test_priors_name_must_be_a_choice(self):
        self.assertProblem(nav_card({'priors': {'fly': {'n': 1, 'mean': 0}}}), 'mission.nav.priors.fly')
        self.assertProblem(nav_card({'commit_ms': {'fly': 1000}}), 'mission.nav.commit_ms.fly')

    def test_bad_priors_values(self):
        self.assertProblem(nav_card({'priors': {'wait': {'n': 9, 'mean': 0}}}), 'mission.nav.priors.wait.n')
        self.assertProblem(nav_card({'priors': {'wait': {'n': 1, 'mean': 2}}}), 'mission.nav.priors.wait.mean')

    def test_bad_key_section(self):
        self.assertProblem(nav_card({'key': {'top_y': 0.7, 'low_y': 0.6}}), 'mission.nav.key: top_y는 low_y보다 작아야 한다')
        self.assertProblem(nav_card({'key': {'top_y': 0.5, 'low_y': 0.5}}), 'mission.nav.key: top_y는 low_y보다 작아야 한다')
        self.assertProblem(nav_card({'key': {'nope': 1}}), 'mission.nav.key: 알 수 없는 키')
        self.assertProblem(nav_card({'key': {'fields': ['r', 'x']}}), 'mission.nav.key.fields')
        self.assertProblem(nav_card({'key': 3}), 'mission.nav.key: 객체가 아니다')

    def test_not_an_object(self):
        self.assertProblem(nav_card([]), 'mission.nav: 객체가 아님')

    def test_needs_forward_control(self):
        no_forward = {'interact': {'key': 'e', 'ms': 300}, 'look': {'units_per_degree': 12.5}}
        self.assertProblem(nav_card({}, controls=no_forward), 'mission.nav: controls.forward.key')
        self.assertProblem(nav_card({}, controls=dict(no_forward, forward=None)), 'mission.nav: controls.forward.key')

    def test_garbage_does_not_raise(self):
        for g in (None, 1, 'x', [], {}, {'priors': 3, 'commit_ms': [], 'key': None, 'cross': 'x', 'reward': []}):
            validate_card(nav_card(g))


class CardNavTest(unittest.TestCase):
    @staticmethod
    def load(game):
        return GameCard.load(GAMES / game / 'gamecard.json')

    def test_cyberpunk_card_loads_with_nav(self):
        path = GAMES / 'cyberpunk2077' / 'gamecard.json'
        raw = flatten(json.loads(path.read_text(encoding='utf-8')))[0]
        self.assertEqual(validate_card(raw), [])
        card = self.load('cyberpunk2077')
        nav = card.mission()['nav']
        self.assertIn('priors', nav)

    def test_cyberpunk_nav_builds_params(self):
        nav = self.load('cyberpunk2077').mission()['nav']
        self.assertEqual(NavParams.check(nav), [])
        p = NavParams.from_spec(nav)
        self.assertTrue(set(nav['priors']) <= set(CHOICES))
        self.assertEqual(set(p.priors), set(CHOICES))
        for c in nav['priors']:
            with self.subTest(choice=c):
                self.assertEqual(p.prior(c), (float(nav['priors'][c]['n']), float(nav['priors'][c]['mean'])))
        defaults = NavParams()
        self.assertEqual(dict(p.commit_ms), dict(defaults.commit_ms))       # 카드는 약속 시간을 덮어쓰지 않는다
        self.assertEqual(p.weights, defaults.weights)

    def test_other_cards_have_no_nav_and_keep_their_sections(self):
        for game in ('arena', 'gta5', 'stardew', 'unload'):
            with self.subTest(game=game):
                card = self.load(game)          # load가 검증한다(문제가 있으면 CardError)
                spec = card.data.get('mission')
                got = card.mission()
                if spec is None:
                    self.assertIsNone(got)
                    continue
                self.assertNotIn('nav', got)
                want = {}
                for name, defaults in DEFAULT_MISSION.items():
                    if name != 'nav' and spec.get(name) is not None:
                        sec = copy.deepcopy(defaults)
                        sec.update(copy.deepcopy(spec[name]))
                        want[name] = sec
                self.assertEqual(got, want)


if __name__ == '__main__':
    unittest.main()
