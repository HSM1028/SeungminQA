"""미션 행동의 조립 시험. 카드에 mission 절이 있을 때만 Agent의 루트 트리·신호·감시가 바뀌는지 본다.
실제 게임·입력은 쓰지 않는다(가상 게임이 프레임원·구동기). 시험: python -m unittest agent.tests.test_mission_wiring"""
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from agent.bt import TickContext, default_registry, load_tree, validate_tree
from agent.contracts import MOUSE_KEYS, Belief, Blackboard, Observation, Status, null_emit
from agent.runtime import trees
from agent.runtime.agent import Agent
from agent.runtime.leaves import look_units, register_runtime_leaves
from agent.runtime.mission_combat import register_combat_leaves
from agent.runtime.mission_dist import register_dist_leaves
from agent.runtime.mission_leaves import register_mission_leaves
from agent.runtime.mission_steer import register_marker_leaves
from agent.runtime.mission_trees import mission_library
from agent.runtime.route_leaves import register_route_leaves
from agent.runtime.skills import register_skill_leaves
from agent.tests.simgame import FakeClock, SimGame
from agent.world.gamecard import GameCard

GAMES = Path(__file__).resolve().parents[2] / 'games'


class NoText:
    """OCR 대역. 글자를 읽지 않는다."""

    def read(self, image) -> str:
        return ''


def game_files(name: str) -> tuple:
    card = GameCard.load(GAMES / name / 'gamecard.json')
    path = GAMES / name / 'trees.json'
    return card, (json.loads(path.read_text(encoding='utf-8')) if path.exists() else {})


def build_agent(name: str, **kw) -> Agent:
    """session.py가 하는 대로 카드와 trees.json으로 Agent를 만든다(가상 프레임원·구동기, 탐침·깊이·장소 지각 없음)."""
    card, game_trees = game_files(name)
    clock = FakeClock()
    game = SimGame(clock)
    return Agent(card, game, game, clock=clock, inline_perception=True, probe=False, ocr=NoText(), marker_ocr=NoText(),
                 depth=False, place=False, extra_library=game_trees.get('library'),
                 task_subtrees=game_trees.get('tasks'), goal=game_trees.get('default_goal'), **kw)


def names(children: list) -> list:
    return [c.get('name') for c in children]


def mission_names(spec) -> set:
    """스펙 어디에든 task_mission·mission_* 이름이 있는지 모은다."""
    found = set()
    if isinstance(spec, dict):
        for key in ('name', 'ref'):
            v = spec.get(key)
            if isinstance(v, str) and (v == 'task_mission' or v.startswith('mission_')):
                found.add(v)
        for v in spec.values():
            found |= mission_names(v)
    elif isinstance(spec, list):
        for v in spec:
            found |= mission_names(v)
    return found


class FakeCard:
    """mission()만 있는 카드 대역. mission_library가 보는 것은 이것뿐이다."""

    def __init__(self, spec) -> None:
        self._spec = spec

    def mission(self):
        return self._spec


class CyberpunkWiringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.card, cls.trees = game_files('cyberpunk2077')
        cls.agent = build_agent('cyberpunk2077')

    def test_root_order_is_plan_then_task_mission_then_route_then_gameplay_default(self):
        root = trees.build_root(self.card, self.agent.library, None, self.trees['tasks'])
        order = names(root['children'])
        i = order.index('plan')
        self.assertEqual(order[i + 1:i + 3], ['task_mission', 'route'])
        self.assertEqual(len(order), i + 4)                       # 탐침을 끈 구성이라 plan 뒤는 이 셋뿐이다
        self.assertEqual(root['children'][-1], trees.subtree('explore_roam'))
        self.assertEqual(root['children'][i + 1]['children'][1], trees.subtree('task_mission'))

    def test_library_has_task_mission_but_not_mission_dialog(self):
        self.assertIn('task_mission', self.agent.library)
        self.assertNotIn('mission_dialog', self.agent.library)    # 카드에 mission.choice가 없다
        self.assertEqual(self.agent.missing_defaults, [])
        self.assertEqual(validate_tree(trees.build_root(self.card, self.agent.library, None, self.trees['tasks']),
                                       self.agent.registry, self.agent.library), [])

    def test_default_goal_selects_the_mission_task(self):
        self.assertEqual(self.trees['default_goal'], {'type': 'mission'})
        self.assertEqual(self.trees['tasks'], {'mission': 'task_mission'})
        self.assertEqual(self.agent.bb.get('goal'), {'type': 'mission'})

    def test_task_mission_starts_with_pitch_restore_then_combat(self):
        # 27차(20261205-091606): 무기를 꺼내고(mission_draw), 겨눌 적이 없으면 물러나고(mission_retreat), 그 밖의 전투 중에는 선다
        # 12-05: 회복(mission_heal)은 전투 시작 뒤 at_ms에 탭하고 늘 FAILURE라 뒤 가지를 끊지 않는다
        # 12-05 Head(G): 빠져나가기(mission_breakaway)는 교전 앞이다(달리는 동안 해골이 보여도 서지 않는다)
        # R15: 카드 breakaway는 미니맵 경로 쪽 돌파다. deaths 키가 없어 감시자(mission.retreat으로 만든다)는 combat_death만 낸다
        # 12-05 Head(H): 웅크리기(mission_crouch)는 맨 앞 곁가지다(늘 FAILURE). mission.stealth도 DeathStreak를 쓴다
        self.assertIsNotNone(self.agent.death_streak)
        self.assertIsNotNone(self.agent.stealth)
        # 12-05 Head U5: 자리 옮기기(mission_relocate)는 물러나기 뒤, 제자리 서기 앞이다
        # 12-05 Head U5c: 조준선 빨강 발사(mission_reticle_red)는 고립 갈매기표 교전 뒤, 엄폐물 돌기 앞이다
        # 12-05 Head U4b: 맞은 쪽으로 돌기(mission_hit_turn)와 돈 뒤 서기(mission_hit_hold)는 조준선 빨강 발사 바로 뒤, 엄폐물 돌기 앞이다
        # 12-05 Head U6: 무기 바꾸기(mission_weapon_switch)와 재장전(mission_reload)은 무기 꺼내기 뒤, 회복·교전 앞이다(늘 FAILURE)
        # 12-05 Head U8a: 전투 중 웅크리기(mission_combat_posture)는 무기 가지 뒤, 회복 앞이다(늘 FAILURE)
        # 12-06 Head U10: 발사 누름 감시(mission_fire_hold)는 맨 앞 곁가지다(늘 FAILURE)
        # A3: 전투 스킬(mission_skill)은 웅크리기 가지 뒤, 회복 앞이다(늘 FAILURE)
        self.assertEqual(names(self.agent.library['task_mission']['children'])[:19],
                         ['mission_fire_hold', 'mission_crouch', 'mission_pitch', 'mission_draw', 'mission_weapon_switch', 'mission_reload',
                          'mission_combat_posture', 'mission_skill', 'mission_heal', 'mission_breakaway', 'mission_combat',
                          'mission_chevron', 'mission_reticle_red', 'mission_hit_turn', 'mission_hit_hold', 'mission_cover',
                          'mission_retreat', 'mission_relocate', 'mission_combat_hold'])

    def test_reticle_red_branch_follows_the_card_clause(self):
        # 12-05 Head U5c: 카드 mission.combat.reticle_red 절이 있을 때만 가지가 있다. 절을 지우면 없다
        children = self.agent.library['task_mission']['children']
        branch = children[names(children).index('mission_reticle_red')]
        self.assertEqual(branch, trees.guard('mission_reticle_red', trees.cond('reticle_red_ready'),
                                             trees.act('fire_reticle_red')))
        data = json.loads((GAMES / 'cyberpunk2077' / 'gamecard.json').read_text(encoding='utf-8'))
        self.assertEqual(data['mission']['combat']['reticle_red']['streak'], 2)
        del data['mission']['combat']['reticle_red']
        lib = mission_library(GameCard.from_dict(data))
        without = names(lib['task_mission']['children'])
        self.assertNotIn('mission_reticle_red', without)
        self.assertEqual(without, [n for n in names(children) if n != 'mission_reticle_red'])

    def test_hit_turn_branches_follow_the_card_clause(self):
        # 12-05 Head U4b: 카드 mission.combat.hit_turn 절이 있을 때만 두 가지가 있다. 절을 지우면 둘 다 없다
        children = self.agent.library['task_mission']['children']
        by_name = dict(zip(names(children), children))
        self.assertEqual(by_name['mission_hit_turn'], trees.guard('mission_hit_turn', trees.cond('hit_turn_ready'),
                                                                  trees.act('turn_to_hit')))
        self.assertEqual(by_name['mission_hit_hold'], trees.guard('mission_hit_hold', trees.cond('hit_turn_holding'),
                                                                  trees.act('noop')))
        data = json.loads((GAMES / 'cyberpunk2077' / 'gamecard.json').read_text(encoding='utf-8'))
        clause = data['mission']['combat']['hit_turn']
        self.assertEqual({k: clause[k] for k in ('min_deg', 'streak', 'gap_ms', 'hold_ms', 'gain', 'target_ms', 'behind_deg', 'behind_gain', 'scan_gap_ms')},
                         {'min_deg': 60, 'streak': 2, 'gap_ms': 4000, 'hold_ms': 1500, 'gain': 0.5, 'target_ms': 1000,
                          'behind_deg': 145, 'behind_gain': 1.0, 'scan_gap_ms': 6000})   # 12-05 Head U4c, R9
        self.assertIn('45차', clause['note'])
        del data['mission']['combat']['hit_turn']
        lib = mission_library(GameCard.from_dict(data))
        without = names(lib['task_mission']['children'])
        self.assertNotIn('mission_hit_turn', without)
        self.assertNotIn('mission_hit_hold', without)
        self.assertEqual(without, [n for n in names(children) if n not in ('mission_hit_turn', 'mission_hit_hold')])

    def test_weapon_branches_follow_the_card_clause(self):
        # 12-05 Head U6: 카드 mission.weapon의 switch·reload 하위 절이 있을 때만 각 가지가 있다. 무기 꺼내기 뒤, 회복·교전 앞이다
        children = self.agent.library['task_mission']['children']
        by_name = dict(zip(names(children), children))
        self.assertEqual(by_name['mission_weapon_switch'], trees.guard('mission_weapon_switch', trees.cond('weapon_switch_ready'),
                                                                       trees.act('switch_weapon')))
        self.assertEqual(by_name['mission_reload'], trees.guard('mission_reload', trees.cond('reload_ready'),
                                                                trees.act('tap_reload')))
        data = json.loads((GAMES / 'cyberpunk2077' / 'gamecard.json').read_text(encoding='utf-8'))
        weapon = data['mission']['weapon']
        self.assertEqual(weapon['switch'], {'keys': ['1', '2', '3'], 'wait_ms': 1500, 'tap_ms': 80})
        self.assertEqual(weapon['reload'], {'key': 'r', 'gap_ms': 3000, 'tap_ms': 80, 'mag_max': 0})
        full = names(children)
        for drop, gone in (('switch', ('mission_weapon_switch',)), ('reload', ('mission_reload',))):
            with self.subTest(drop=drop):
                data = json.loads((GAMES / 'cyberpunk2077' / 'gamecard.json').read_text(encoding='utf-8'))
                del data['mission']['weapon'][drop]
                without = names(mission_library(GameCard.from_dict(data))['task_mission']['children'])
                self.assertEqual(without, [n for n in full if n not in gone])
        data = json.loads((GAMES / 'cyberpunk2077' / 'gamecard.json').read_text(encoding='utf-8'))
        del data['mission']['weapon']
        without = names(mission_library(GameCard.from_dict(data))['task_mission']['children'])
        self.assertEqual(without, [n for n in full if n not in ('mission_weapon_switch', 'mission_reload')])

    def test_no_control_uses_a_mouse_key(self):
        # 발사 키는 mission.combat.fire_key에만 둔다. controls에 있으면 SLM 행동 목록과 이름으로 누르는 잎에 샌다
        for name, spec in self.card.data['controls'].items():
            key = spec.get('key') if isinstance(spec, dict) else None
            self.assertNotIn(key, MOUSE_KEYS, name)

    def test_monitor_and_report(self):
        self.assertIsNotNone(self.agent.mission)
        self.assertIsInstance(self.agent.report()['mission'], dict)

    def test_marker_dist_reader_uses_the_injected_ocr(self):
        self.assertIsNotNone(self.agent.marker_dist)               # 시험 대역을 쓰니 Tesseract 유무와 상관없다
        self.assertIsInstance(self.agent.report()['marker_dist'], dict)

    def test_dist_bias_producer_and_report(self):
        self.assertIsNotNone(self.agent.dist_bias)
        self.assertEqual(self.agent.report()['dist_bias'], self.agent.dist_bias.stats())
        self.assertEqual(self.agent.report()['dist_bias']['issued'], 0)

    def test_loop_heading_producer_and_report(self):
        self.assertIsNotNone(self.agent.loop_heading)
        self.assertEqual(self.agent.report()['loop_heading'], self.agent.loop_heading.stats())
        self.assertEqual(self.agent.report()['loop_heading']['state'], 'idle')


class TalkHoldAgentLoopTest(unittest.TestCase):
    """Agent.tick 전체로 돈다. 대화 키를 누른 뒤(bb.talk_pressed_ns) 대화 표시 없이 idle_ms(20초)가 지날 때까지 걷지 않는다.
    26차(20261205-085507): 선택지 F 뒤 걸어 나가 대사가 끊겼다. 대화가 확인되지 않으면 confirm_ms(10초) 뒤 풀고 그 안내를 막는다
    (29차 20261205-095131: 서 있는 NPC의 '[F] Talk' bark)."""

    def make(self):
        self.state = {'sub': False}

        def fake(image):
            return {'combat': False, 'route_visible': False, 'marker_seen': True, 'marker_bearing': 0.0,
                    'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.4, 'talk_sub': self.state['sub']}
        self.events = []
        return build_agent('cyberpunk2077', extra_signals=[fake], emit=lambda src, kind, data: self.events.append((kind, data)))

    def test_bark_press_stands_until_confirm_ms_then_walks_and_blocks_the_cue(self):
        agent = self.make()
        game, clock = agent.source, agent.clock

        def run(ticks) -> list:
            out = []
            for _ in range(ticks):
                n = len(game.intents)
                agent.tick()
                clock.advance(100)
                game.step()
                out.append(game.intents[n:])
            return out

        walks = lambda per_tick: any(i.key == 'w' and i.kind == 'hold' for tick in per_tick for i in tick)
        run(30)
        agent.bb.set('mission_prompt', {'text': '(cue)', 'tries': 1, 'blocked': {}})
        agent.bb.set('talk_pressed_ns', clock())
        held = run(95)
        self.assertFalse(walks(held[2:]))
        self.assertTrue(walks(run(30)))                               # 10초 뒤 풀려 다시 걷는다
        self.assertEqual(agent.report()['talk_hold'], {'starts': 1, 'ends': {'no_talk': 1}, 'active': False})
        self.assertEqual([d for k, d in self.events if k == 'prompt_blocked'], [{'text': '(cue)', 'tries': 1, 'block_ms': 60000}])
        self.assertEqual(agent.bb.get('talk_hold')['block']['text'], '(cue)')

    def test_press_stops_walking_until_idle(self):
        agent = self.make()
        self.assertIsNotNone(agent.talk_hold)
        game, clock = agent.source, agent.clock

        def run(ticks) -> list:
            out = []
            for _ in range(ticks):
                n = len(game.intents)
                agent.tick()
                clock.advance(100)
                game.step()
                out.append(game.intents[n:])
            return out

        def walks(per_tick) -> bool:
            return any(i.key == 'w' and i.kind == 'hold' for tick in per_tick for i in tick)

        self.assertTrue(walks(run(30)))                               # 마커가 정면이라 걷는다
        agent.bb.set('talk_pressed_ns', clock())
        self.state['sub'] = True                                      # 대사 자막이 떠 대화로 확인된다
        held = run(5)
        self.state['sub'] = False
        held += run(190)
        self.assertTrue(agent.bb.get('talk_hold')['active'])
        self.assertFalse(walks(held[2:]))                             # 제자리에 선다
        self.assertTrue(walks(run(30)))                               # 20초 뒤 풀려 다시 걷는다
        self.assertEqual(agent.report()['talk_hold'], {'starts': 1, 'ends': {'idle': 1}, 'active': False})


class DamageAgentLoopTest(unittest.TestCase):
    """Agent.tick 전체로 돈다. 전투 신호가 꺼진 gameplay에서 화상 아이콘이 뜨면 뒤로 물러나고(s) 돌아서서(look) 걷는다(w).
    24차(20261205-080558) 577~676초: 불타는 밴 문틀에 붙어 서서 체력이 198에서 79로 줄었다."""

    def run_case(self, combat=False, press=False):
        state = {'burn': False}

        def fake(image):
            return {'combat': combat, 'route_visible': False, 'marker_seen': True, 'marker_bearing': 0.0,
                    'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.4, 'burn_cue': state['burn'], 'hp_bar': False,
                    'enemy_seen': False}
        agent = build_agent('cyberpunk2077', extra_signals=[fake])
        self.assertIsNotNone(agent.damage_reflex)
        game, clock = agent.source, agent.clock

        def run(ticks) -> list:
            out = []
            for _ in range(ticks):
                n = len(game.intents)
                agent.tick()
                clock.advance(100)
                game.step()
                out.append(game.intents[n:])
            return out

        run(30)
        if press:
            agent.bb.set('talk_pressed_ns', clock())
            run(5)
        state['burn'] = True
        first = run(3)
        state['burn'] = False
        return agent, first + run(60)

    @staticmethod
    def held(per_tick, key) -> list:
        return [any(i.key == key and i.kind == 'hold' for i in tick) for tick in per_tick]

    def test_burn_backs_off_turns_and_walks_away(self):
        agent, per_tick = self.run_case()
        back, fwd = self.held(per_tick, 's'), self.held(per_tick, 'w')
        self.assertTrue(any(back[:5]))                                 # 곧바로 뒤로 물러난다
        first_back = back.index(True)
        self.assertFalse(any(fwd[first_back:first_back + 14]))           # 물러나는 1.5초 동안 앞으로 가지 않는다
        self.assertTrue(any(i.kind == 'move' and i.tag == 'look' for tick in per_tick[first_back:first_back + 20] for i in tick))   # 돌아선다
        self.assertTrue(any(fwd[first_back + 15:first_back + 50]))        # 그쪽으로 걷는다
        self.assertEqual(agent.report()['damage_reflex'], {'starts': {'burn': 1}, 'ends': {'done': 1}, 'active': False})

    def test_combat_keeps_the_combat_branch_and_no_reflex(self):
        agent, per_tick = self.run_case(combat=True)
        self.assertFalse(any(self.held(per_tick, 's')))
        self.assertEqual(agent.report()['damage_reflex'], {'starts': {}, 'ends': {}, 'active': False})

    def test_reflex_wins_over_the_talk_hold(self):
        agent, per_tick = self.run_case(press=True)
        self.assertTrue(agent.bb.get('talk_hold')['active'])
        self.assertTrue(any(self.held(per_tick, 's')))


class RetreatAgentLoopTest(unittest.TestCase):
    """Agent.tick 전체로 돈다. 27차(20261205-091606) 253~256초처럼 전투가 켜졌는데 해골이 안 보이고 경로가 보인다.
    예전에는 follow_route가 무기를 넣은 채 달렸다. 이제 무기를 꺼내고(탭 1번), 물러나기 3번 뒤에는 제자리에 선다."""

    def run_agent(self, combat, ticks):
        def fake(image):
            return {'combat': combat, 'enemy_seen': False, 'enemy_count': 0, 'route_visible': True, 'route_bearing': 0.0,
                    'marker_seen': True, 'marker_bearing': 0.0, 'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.4}
        self.events = []
        agent = build_agent('cyberpunk2077', extra_signals=[fake], emit=lambda src, kind, data: self.events.append((src, kind, data)))
        game, clock = agent.source, agent.clock
        per_tick = []
        for _ in range(ticks):
            n = len(game.intents)
            agent.tick()
            clock.advance(100)
            game.step()
            per_tick.append(game.intents[n:])
        return agent, per_tick

    def test_draws_once_retreats_three_times_then_stands(self):
        agent, per_tick = self.run_agent(True, 200)
        sent = [i for tick in per_tick for i in tick]
        self.assertEqual([(i.key, i.tag) for i in sent if i.kind == 'tap'],
                         [('mouse_left', 'draw'), ('x', 'heal'), ('x', 'heal')])                       # 회복은 전투 시작 뒤 +1.5·+3.0초
        self.assertEqual([(d['n'], d['ms'] // 100) for s, k, d in self.events if k == 'heal_tap'], [(1, 15), (2, 30)])
        self.assertEqual({i.ms for i in sent if i.kind == 'tap' and i.tag == 'heal'}, {150})
        self.assertEqual({i.tag for i in sent if i.kind == 'hold' and i.key == 'w'}, {'retreat', 'relocate'})   # 경로 달리기 없음
        relocated = {i.key for i in sent if i.kind == 'hold' and i.tag == 'relocate'}
        self.assertTrue({'a', 'w'} <= relocated <= {'a', 'd', 'w'}, relocated)   # U5: 물러나기 3번 뒤 옆걸음(번갈아)·전진
        self.assertFalse(any(i.tag in ('route', 'detour', 'sprint') for i in sent))
        ends = [d for s, k, d in self.events if k == 'retreat_end']
        self.assertEqual([d['reason'] for d in ends], ['done'] * 3)                 # 세 번째도 끊기지 않고 끝까지 한다
        half = look_units(agent.card, 180)
        turns = sum(i.dx for i in sent if i.kind == 'move' and i.tag == 'look')
        self.assertEqual(turns % (2 * half), 0)                                     # 끝나면 적 쪽(처음 방향)을 본다
        holds = [i for i, tick in enumerate(per_tick) if any(x.kind == 'hold' and x.tag == 'retreat' for x in tick)]
        after = [x for tick in per_tick[holds[-1] + 1:] for x in tick if x.kind == 'hold']
        self.assertEqual({x.tag for x in after}, {'relocate'})   # 물러나기 상한 뒤에는 서지 않고 자리를 옮긴다(U5, 진척 없음)
        self.assertLess(holds[-1], 160)

    def test_hold_ends_after_45_seconds_without_the_skull_and_the_route_runs(self):
        # 전투 신호가 붙어 버려도 영영 서 있지 않는다(Head 12-05 상한)
        agent, per_tick = self.run_agent(True, 520)
        timeouts = [(i, d) for i, (s, k, d) in enumerate(self.events) if k == 'combat_hold_timeout']
        self.assertEqual(len(timeouts), 1)
        self.assertGreaterEqual(timeouts[0][1]['ms'], 45000)
        stood = per_tick[200:440]
        self.assertEqual({x.tag for tick in stood for x in tick if x.kind == 'hold'}, {'relocate'})   # 상한 전에는 경로 대신 자리 옮기기(U5)
        after = [i for tick in per_tick[460:] for i in tick]
        self.assertTrue(any(i.kind == 'hold' and i.key == 'w' and i.tag not in ('retreat', 'relocate') for i in after))
        self.assertFalse(any(i.tag == 'relocate' and i.kind == 'hold' for i in after))  # 상한 뒤(combat_on 거짓)에는 옮기지 않는다
        self.assertEqual([i for i in after if i.kind == 'tap' and i.key in MOUSE_KEYS], [])   # 풀린 뒤 무기를 다시 꺼내지 않는다

    def test_without_combat_the_route_runs_as_before(self):
        agent, per_tick = self.run_agent(False, 60)
        sent = [i for tick in per_tick for i in tick]
        self.assertEqual([(i.key, i.tag) for i in sent if i.kind == 'tap'], [('c', 'crouch')])   # 12-05 stealth deaths 0: 첫 목숨 웅크리기만
        self.assertTrue(any(i.kind == 'hold' and i.key == 'w' and i.tag != 'retreat' for i in sent))


class CoverAgentLoopTest(unittest.TestCase):
    """Agent.tick 전체로 돈다(12-05 Head U2). 38차 20261205-163408처럼 전투 중 해골(갈매기표)은 안 보이고 갈매기표 없는 마름모(엄폐물 뒤 적)만
    보인다. 예전에는 180도 돌아 물러났다. 이제 마름모 쪽으로 돌기만 하고 쏘지 않는다(무기 꺼내기 탭 한 번뿐)."""

    def run_agent(self, yaw, ticks=80):
        def fake(image):
            return {'combat': True, 'enemy_seen': False, 'enemy_count': 0, 'enemy_cover': True, 'enemy_cover_yaw': yaw,
                    'route_visible': True, 'route_bearing': 0.0, 'marker_seen': True, 'marker_bearing': 0.0,
                    'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.4}
        self.events = []
        agent = build_agent('cyberpunk2077', extra_signals=[fake], emit=lambda src, kind, data: self.events.append((src, kind, data)))
        game, clock = agent.source, agent.clock
        sent = []
        for _ in range(ticks):
            n = len(game.intents)
            agent.tick()
            clock.advance(100)
            game.step()
            sent += game.intents[n:]
        return agent, sent

    def test_turns_toward_the_cover_marker_and_never_fires_or_retreats(self):
        agent, sent = self.run_agent(20.0)
        self.assertEqual([(i.key, i.tag) for i in sent if i.key in MOUSE_KEYS], [('mouse_left', 'draw')])   # 쏘지 않는다
        self.assertFalse(any(k in ('retreat_start', 'engage_start') for s, k, d in self.events))
        turns = [d for s, k, d in self.events if k == 'cover_turn']
        self.assertGreaterEqual(len(turns), 10)
        self.assertEqual({i.tag for i in sent if i.kind == 'move'}, {'look'})
        self.assertEqual({i.tag for i in sent if i.kind == 'hold'}, {'relocate'})   # 걷기·달리기·물러나기 없음(진척 없으면 U5 자리 옮기기)

    def test_centred_cover_marker_stands_still(self):
        agent, sent = self.run_agent(0.0)
        self.assertEqual([(i.key, i.tag) for i in sent if i.key in MOUSE_KEYS], [('mouse_left', 'draw')])
        self.assertFalse(any(k in ('retreat_start', 'cover_turn') for s, k, d in self.events))
        self.assertFalse(any(i.kind == 'move' for i in sent))
        holds = [i for i in sent if i.kind == 'hold']
        self.assertEqual({i.tag for i in holds}, {'relocate'})             # 3초 진척 없으면 자리를 옮긴다(U5)


class HitTurnAgentLoopTest(unittest.TestCase):
    """Agent.tick 전체로 돈다. 12-05 Head U4b, 45차 20261205-201459: 해골이 잠깐 보인 뒤 사라지고 피격 방향 호가 등 뒤(-118도)에 계속 뜬다.
    사이버펑크 카드 값(min_deg 60, streak 2, gap 4000 ms, hold 1500 ms, target 1000 ms, behind 145도)으로 한 번 돌고, 서 있는 동안 자리 옮기기·물러나기·경로가 돌지 않는다.
    12-05 Head U4c: 해골이 보인 뒤 1초는 돌지 않는다(해골이 k < 3에 보이면 약 1.2초째 틱부터 돈다)."""

    ARC_FROM = 5                                                              # 관측 번호: 이때부터 호가 -118도로 이어진다

    def run_agent(self, ticks=80, deg=-118.0, hp_drop_k=None, skull_until=3, scan=False, scan_until=None):
        """deg는 호 각(숫자 또는 관측 번호 -> 각), hp_drop_k는 이 관측 번호부터 체력이 200 -> 150(새 피격), skull_until은 이 관측 번호 전까지 해골이 보인다, scan이면 bb.route_scan_active가 True다(R9 훑기 중), scan_until이 있으면 bb.route_scan_until_ns로 쓴다."""
        state = {'k': 0}

        def fake(image):
            k = state['k']
            state['k'] += 1
            skull = k < skull_until
            hp = 150 if hp_drop_k is not None and k >= hp_drop_k else 200
            return {'combat': True, 'enemy_seen': skull, 'enemy_count': int(skull), 'enemy_yaw': 0.0, 'enemy_pitch': 0.0,
                    'hp': hp, 'hp_read': hp, 'enemy_chevron': False, 'enemy_chevron_x': -1.0, 'enemy_chevron_y': -1.0,
                    'enemy_chevron_w': 0, 'enemy_chevron_h': 0, 'enemy_chevron_ring': 0.0, 'enemy_chevron_yaw': 0.0,
                    'enemy_chevron_pitch': 0.0, 'route_visible': True, 'route_bearing': 0.0,
                    'marker_seen': True, 'marker_bearing': 0.0, 'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.4,
                    'hit_direction_deg': (deg(k) if callable(deg) else deg) if k >= self.ARC_FROM else None}
        self.events = []
        self.stamped = []
        self.per_tick = []

        def emit(src, kind, data):
            self.events.append((src, kind, data))
            self.stamped.append((len(self.per_tick), kind, data))
        agent = build_agent('cyberpunk2077', extra_signals=[fake], emit=emit)
        game, clock = agent.source, agent.clock
        for _ in range(ticks):
            if scan:
                agent.bb.set('route_scan_active', True)
                if scan_until is not None:
                    agent.bb.set('route_scan_until_ns', scan_until)
            n = len(game.intents)
            agent.tick()
            clock.advance(100)
            game.step()
            self.per_tick.append(game.intents[n:])
        return agent

    def turns(self):
        return [(k, d) for k, kind, d in self.stamped if kind == 'hit_turn']

    def test_turns_once_toward_the_arc_and_stands_for_hold_ms_without_relocating_or_retreating(self):
        agent = self.run_agent()
        card = game_files('cyberpunk2077')[0]
        turns = self.turns()
        self.assertGreaterEqual(len(turns), 1)
        k_turn, data = turns[0]
        self.assertGreaterEqual(k_turn, self.ARC_FROM + 1)                    # 연속 2관측이 있어야 돈다
        self.assertEqual(data, {'deg': -118.0, 'units': look_units(card, -118.0 * 0.5), 'behind': False, 'gain': 0.5})   # 카드 gain 0.5(52차: 호 각은 방위의 약 2배)
        moves = [i for i in self.per_tick[k_turn] if i.kind == 'move']
        self.assertEqual(sum(i.dx for i in moves), data['units'])             # 가로만, 세로·발사 없음
        self.assertTrue(all(i.dy == 0 for i in moves))
        self.assertFalse([i for i in self.per_tick[k_turn] if i.key in MOUSE_KEYS])
        self.assertEqual(len([1 for k, d in turns if k < k_turn + 40]), 1)    # 4초 미만에는 다시 돌지 않는다(정확히 4초째 틱은 gap이 지나 돈다)
        self.assertGreaterEqual(agent.bb.get('hit_dir_streak')['n'], 2)
        busy = ('relocate', 'retreat', 'route', 'detour', 'sprint', 'forward')
        for k in range(k_turn + 1, k_turn + 15):                              # 돈 뒤 1.5초(12-05 U4c: hold_ms 1200 -> 1500)
            self.assertEqual([i for i in self.per_tick[k] if i.tag in busy], [], k)
        self.assertFalse(any(kind in ('relocate_start', 'retreat_start') and k_turn <= k <= k_turn + 14
                             for k, kind, d in self.stamped))
        starts = [k for k, kind, d in self.stamped if kind in ('relocate_start', 'retreat_start') and k > k_turn]
        self.assertTrue(starts)                                                # 서기가 풀리면 자리 옮기기·물러나기가 다시 돈다(대조군)
        self.assertGreaterEqual(starts[0], k_turn + 15)

    def test_the_hold_blocks_relocation_for_1500_ms_after_the_turn_not_1200(self):
        # 12-05 Head U4c: 53차에서 돌기와 자리 옮기기가 사격 시간을 먹었다. hit_hold 가지가 cover·retreat·relocate보다 앞이라 돈 뒤 1.5초는 막는다
        self.run_agent()
        k_turn = self.turns()[0][0]
        relocate = [k for k, kind, d in self.stamped if kind == 'relocate_start']
        self.assertFalse([k for k in relocate if k_turn <= k < k_turn + 15])
        holds = [i for k in range(k_turn + 1, k_turn + 15) for i in self.per_tick[k]]
        self.assertEqual([i for i in holds if i.tag in ('relocate', 'retreat')], [])

    def test_an_unbroken_arc_with_a_new_hit_turns_again_after_gap_ms_but_not_before(self):
        # 12-05 Main: 첫 돌기가 덜 돌았거나 공격자가 계속 등 뒤면 호가 -118도로 이어진다. 돌기 뒤 streak관측이 다시 모이고 2초가 지나고
        # 돌기 뒤 새 피격(체력 감소)이 있으면 다시 돈다
        self.run_agent(hp_drop_k=20, ticks=100)               # U8c: 도는 교전을 1.2초 붙들어 첫 돌기가 늦다. 새 피격은 그 뒤여야 한다
        turns = self.turns()
        self.assertGreaterEqual(len(turns), 2)
        (k1, _), (k2, _) = turns[0], turns[1]
        self.assertGreaterEqual(k2 - k1, 40)                                  # 틱 100 ms, gap_ms 4000(U4c: 2000 -> 4000)
        # 둘째 돌기는 물러나기(k 42~88)가 끝난 뒤에 돈다(돌던 물러나기는 끊지 않는다)

    def test_an_unbroken_arc_without_a_new_hit_or_angle_change_turns_only_once(self):
        # 12-05 Main(리뷰 P2): 호가 화면에 고정돼 돌아도 같은 각으로 남으면 2초마다 빙빙 돌지 않는다
        self.run_agent()
        self.assertEqual(len(self.turns()), 1)

    def test_an_angle_change_of_30_degrees_turns_again_without_a_hit(self):
        self.run_agent(deg=lambda k: -118.0 if k < 55 else 118.0, ticks=100)    # 첫 돌기 뒤 gap 4초가 지나서 각이 바뀐다
        turns = self.turns()
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[1][1]['deg'], 118.0)

    def test_a_target_in_front_blocks_the_turn(self):
        # 12-05 Head U4c: 해골이 계속 보이면(정면에 쏠 대상) 호가 등 뒤에 떠 있어도 돌지 않는다. 해골이 사라진 뒤 1초가 지나야 돈다
        self.run_agent(skull_until=80)
        self.assertEqual(self.turns(), [])
        self.run_agent(skull_until=20)                                        # 관측 19(1.9초)까지 해골: 약 2.9초째 틱부터 돈다
        turns = self.turns()
        self.assertEqual(len(turns), 1)
        self.assertGreaterEqual(turns[0][0], 29)

    def test_while_route_scanning_the_turn_is_followed_by_route_not_by_a_noop_stand(self):
        # 12-05 Head R9(54차 20261205-215246): 전투 유지 상한(hold_max_ms 45초) 뒤에는 task_mission이 실패해 route가 도는데, 돈 뒤 서기(noop)가 route를 막았다.
        # 훑기 중(bb.route_scan_active True)에는 서지 않아 돌기 바로 다음 틱부터 route가 걷는다. 훑기가 아니거나 기한(until)이 지났으면 1.5초 선다
        arc = lambda k: -118.0 if (k // 70) % 2 == 0 else 118.0          # 70틱마다 각이 바뀌어(30도 넘게) 새 피격 없이도 다시 돈다
        busy = ('route', 'detour', 'sprint', 'forward')

        def after_last_turn(**kw):
            self.run_agent(ticks=620, deg=arc, **kw)
            k = [x for x, _ in self.turns() if x > 470][0]                # 45초(k 450) 뒤의 첫 돌기
            return [[i for i in self.per_tick[kk] if i.tag in busy] for kk in range(k + 1, k + 15)]

        self.assertTrue(all(after_last_turn(scan=True)))                  # 훑기 중: 돌기 뒤 매 틱 route가 걷는다
        self.assertFalse(any(after_last_turn()))                           # 대조군: 훑기가 아니면 1.5초 선다
        self.assertFalse(any(after_last_turn(scan=True, scan_until=0)))    # until이 지났으면 active여도 훑기가 아니다

    def test_a_behind_arc_turns_big_with_gain_1(self):
        # 12-05 Head U4c: 호가 |각| 145도 넘게 이어지면 0.5가 아니라 1.0으로 한 번 크게 돈다(52·53차: 140도 넘는 각은 호 각 변화가 회전의 약 1.3배)
        self.run_agent(deg=-170.0)
        turns = self.turns()
        self.assertEqual(len(turns), 1)
        card = game_files('cyberpunk2077')[0]
        self.assertEqual(turns[0][1], {'deg': -170.0, 'units': look_units(card, -170.0), 'behind': True, 'gain': 1.0})

    def test_a_sign_flip_near_180_still_turns_once(self):
        # 12-05 Main(리뷰 P1): 공격자가 바로 뒤라 호가 179 / -179로 번갈아 읽혀도 한 번 돈다(마지막 값 쪽으로)
        self.run_agent(deg=lambda k: 179.0 if k % 2 else -179.0)
        turns = self.turns()
        self.assertEqual(len(turns), 1)
        self.assertEqual(abs(turns[0][1]['deg']), 179.0)
        self.assertTrue(turns[0][1]['behind'])                                # 부호가 뒤집혀도 바로 뒤 연속이다

    def test_no_turn_without_two_observations_or_for_a_small_angle(self):
        agent = self.run_agent(deg=-40.0)                                      # 호가 60도 안쪽(앞쪽 옆)이다
        self.assertEqual(self.turns(), [])
        self.assertIsNotNone(agent.bb.get('hit_dir_streak'))
        self.assertEqual(agent.bb.get('hit_dir_streak')['n'], 0)
        agent = self.run_agent(ticks=self.ARC_FROM + 1)                        # 호 관측이 하나뿐이다
        self.assertEqual(self.turns(), [])


class WeaponAgentLoopTest(unittest.TestCase):
    """Agent.tick 전체로 돈다. 12-05 Head U6, 43차: 탄약 000|000에서 163발을 눌렀다. 사이버펑크 카드 값(wait_ms 1500, gap_ms 3000)으로
    탄약이 비면 전투 중 2 -> 3 -> 1을 1.5초 이상 띄워 누르고 멈추며, 탄창만 비면(전투 밖에서도) r을 같은 탄약 확정에 한 번만 누른다."""

    def run_agent(self, mag, reserve, combat=True, ticks=80):
        state = {'k': 0}

        def fake(image):
            state['k'] += 1
            return {'combat': combat, 'enemy_seen': False, 'enemy_count': 0, 'hp': 200, 'hp_read': 200,
                    'route_visible': False, 'marker_seen': True, 'marker_bearing': 0.0, 'marker_edge': 'none',
                    'marker_x': 0.5, 'marker_y': 0.4, 'ammo_mag': mag, 'ammo_reserve': reserve,
                    'ammo_empty': mag == 0 and reserve == 0, 'ammo_low': False}
        self.events = []
        self.stamped = []
        self.per_tick = []

        def emit(src, kind, data):
            self.events.append((src, kind, data))
            self.stamped.append((len(self.per_tick), kind, data))
        agent = build_agent('cyberpunk2077', extra_signals=[fake], emit=emit)
        game, clock = agent.source, agent.clock
        for _ in range(ticks):
            n = len(game.intents)
            agent.tick()
            clock.advance(100)
            game.step()
            self.per_tick.append(game.intents[n:])
        return agent

    def of(self, kind):
        return [(k, d) for k, kind_, d in self.stamped if kind_ == kind]

    def keys_sent(self, tag):
        return [(k, i.key) for k, tick in enumerate(self.per_tick) for i in tick if i.kind == 'tap' and i.tag == tag]

    def test_empty_ammo_in_combat_switches_2_3_1_then_stops(self):
        self.run_agent(0, 0)
        switches = self.of('weapon_switch')
        self.assertEqual([(d['from'], d['to']) for k, d in switches], [('1', '2'), ('2', '3'), ('3', '1')])
        self.assertTrue(all(d['mag'] == 0 and d['reserve'] == 0 for k, d in switches))
        ticks = [k for k, d in switches]
        self.assertGreaterEqual(ticks[1] - ticks[0], 15)                       # 틱 100 ms, wait_ms 1500
        self.assertGreaterEqual(ticks[2] - ticks[1], 15)
        self.assertEqual([key for k, key in self.keys_sent('weapon')], ['2', '3', '1'])
        self.assertEqual(self.of('reload'), [])                                # (0, 0)은 재장전이 아니다
        sent_keys = {i.key for tick in self.per_tick for i in tick}
        self.assertFalse(sent_keys & (set('456789') | {'0', 'c', 'f', 'F', 'mouse_right'}))   # 그 밖의 키는 쓰지 않는다(c·f·F 포함)

    def test_empty_ammo_outside_combat_never_switches(self):
        self.run_agent(0, 0, combat=False)
        self.assertEqual(self.of('weapon_switch'), [])
        self.assertEqual(self.keys_sent('weapon'), [])

    def test_empty_magazine_with_reserve_reloads_once_per_confirmation_even_outside_combat(self):
        for combat in (True, False):
            with self.subTest(combat=combat):
                self.run_agent(0, 30, combat=combat)
                reloads = self.of('reload')
                self.assertEqual(len(reloads), 1)                               # 12-05 리뷰 P1: 탄약이 그대로(같은 확정)면 8초가 지나도 한 번뿐
                self.assertTrue(all(d == {'mag': 0, 'reserve': 30} for k, d in reloads))
                ticks = [k for k, d in reloads]
                self.assertGreaterEqual(ticks[0], 15)                           # 게임 자동 재장전 대기 1.5초가 지난 뒤
                self.assertEqual({key for k, key in self.keys_sent('reload')}, {'r'})
                self.assertEqual(self.of('weapon_switch'), [])

    def test_ammo_left_sends_neither(self):
        self.run_agent(5, 30)
        self.assertEqual(self.of('weapon_switch') + self.of('reload'), [])
        self.assertEqual(self.keys_sent('weapon') + self.keys_sent('reload'), [])


class ChevronAgentLoopTest(unittest.TestCase):
    """Agent.tick 전체로 돈다. 12-05 Head U3: 해골 없이 고립 갈매기표만 정면에 보인다(39차). 쏘는 것은 최근 3초 안 피격이 있고
    전투 신호가 True, 체력 > 0일 때뿐이다."""

    def run_agent(self, combat=True, hp=lambda k: 200 if k < 10 else 150, chevron=lambda k: True, ticks=60,
                  skull=lambda k: False, x=lambda k: 0.5, xh=None, cues=None):
        """cues가 있으면 매 틱 전에 bb에 깊이 view와 R3 키를 쓴다(그 틱 시각 프레임, {'front_blocked', 'side_open_left', 'side_open_right'})."""
        state = {'k': 0}

        def fake(image):
            k = state['k']
            state['k'] += 1
            seen = chevron(k)
            extra = {} if xh is None else {'reticle_state': xh(k)[0], 'hit_confirm': xh(k)[1]}
            return {**extra, 'combat': combat, 'enemy_seen': skull(k), 'enemy_count': int(skull(k)), 'enemy_yaw': 0.0, 'enemy_pitch': 0.0,
                    'hp': hp(k), 'hp_read': hp(k), 'enemy_chevron': seen,
                    'enemy_chevron_x': x(k) if seen else -1.0, 'enemy_chevron_y': 0.36 if seen else -1.0,
                    'enemy_chevron_w': 8 if seen else 0, 'enemy_chevron_h': 5 if seen else 0, 'enemy_chevron_ring': 0.0,
                    'enemy_chevron_yaw': 0.0, 'enemy_chevron_pitch': 0.0, 'route_visible': True, 'route_bearing': 0.0,
                    'marker_seen': True, 'marker_bearing': 0.0, 'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.4}
        self.events = []
        agent = build_agent('cyberpunk2077', extra_signals=[fake], emit=lambda src, kind, data: self.events.append((src, kind, data)))
        game, clock = agent.source, agent.clock
        self.per_tick = []
        for _ in range(ticks):
            n = len(game.intents)
            if cues is not None:
                agent.bb.set('view', {'t_ns': clock()})
                for key, value in cues.items():
                    agent.bb.set(key, value)
            agent.tick()
            clock.advance(100)
            game.step()
            self.per_tick.append(game.intents[n:])
        return agent, [i for tick in self.per_tick for i in tick]

    def shots(self, sent):
        """무기 꺼내기 탭을 뺀 마우스 발사(단발 탭, 또는 U10의 누름)."""
        return [i for i in sent if i.key in MOUSE_KEYS and i.kind in ('tap', 'hold') and i.tag != 'draw']

    def test_a_steady_chevron_keeps_the_combat_hold_past_hold_max_ms(self):
        # 12-05 Head U4a: 40차 232.6초 유지가 풀린 뒤 234~255초 전투 중 경로 이동 41번. 피격이 없어 쏘지는 않는다.
        agent, sent = self.run_agent(hp=lambda k: 200, ticks=520)
        self.assertEqual(self.shots(sent), [])
        self.assertNotIn('combat_hold_timeout', [k for s, k, d in self.events])
        moved = [i for tick in self.per_tick[200:] for i in tick if i.tag in ('route', 'detour', 'sprint', 'forward')]
        self.assertEqual(moved, [])

    def test_no_retreat_until_4_seconds_after_a_steady_chevron_goes(self):
        # U4a로 쏘지 않은 갈매기표도 본 시각이 되어 사라진 뒤 RETREAT_SEEN_MS(4초) 동안 등을 돌리지 않는다(U1)
        agent, sent = self.run_agent(hp=lambda k: 200, chevron=lambda k: k < 30, ticks=120)
        self.assertEqual(self.shots(sent), [])
        first = next(i for i, tick in enumerate(self.per_tick) if any(x.tag == 'retreat' for x in tick))
        self.assertGreaterEqual(first, 30 + 38)
        self.assertLess(first, 30 + 45)

    def test_a_jumping_chevron_does_not_keep_the_combat_hold(self):
        agent, sent = self.run_agent(hp=lambda k: 200, ticks=520, x=lambda k: 0.3 if k % 2 else 0.7)
        timeouts = [d for s, k, d in self.events if k == 'combat_hold_timeout']
        self.assertEqual(len(timeouts), 1)
        self.assertGreaterEqual(timeouts[0]['ms'], 45000)
        after = [i for tick in self.per_tick[460:] for i in tick]
        self.assertTrue(any(i.kind == 'hold' and i.key == 'w' and i.tag != 'retreat' for i in after))   # 대조군: 상한 뒤 경로가 돈다

    def test_recent_hit_and_lone_chevron_fire_and_report(self):
        agent, sent = self.run_agent()
        self.assertTrue(self.shots(sent))
        self.assertEqual({(i.key, i.tag) for i in sent if i.key in MOUSE_KEYS}, {('mouse_left', 'draw'), ('mouse_left', 'fire')})
        fired = [d for s, k, d in self.events if k == 'fire_chevron']
        self.assertEqual(len(fired), len(self.shots(sent)))                     # 쏠 때마다 하나씩, 셀 수 있게
        self.assertEqual(fired[0], {'x': 0.5, 'y': 0.36, 'w': 8, 'h': 5, 'ring': 0.0, 'yaw': 0.0, 'pitch': 0.0, 'reticle': 'unknown'})
        self.assertFalse(any(k == 'retreat_start' for s, k, d in self.events))   # 갈매기표가 보이면 등을 돌리지 않는다

    def test_cyan_crosshair_blocks_fire_and_relocates_instead_of_standing(self):
        # 12-05 Head U5: 42차 86~266초 같은 차 앞에서 34발을 모두 차체(조준선 청록)에 쐈다. 이제 쏘지 않고 3초 뒤 자리를 옮긴다
        agent, sent = self.run_agent(xh=lambda k: ('cyan', False), ticks=120)
        self.assertEqual(self.shots(sent), [])
        self.assertFalse(any(k == 'fire_chevron' for s, k, d in self.events))
        starts = [d for s, k, d in self.events if k == 'relocate_start']
        self.assertGreaterEqual(len(starts), 2)
        self.assertEqual([d['kind'] for d in starts[:2]], ['strafe', 'advance'])
        first = next(i for i, tick in enumerate(self.per_tick) if any(x.tag == 'relocate' for x in tick))
        self.assertGreaterEqual(first, 29)                                   # 전투 시작 뒤 stall_ms(3초)
        self.assertLess(first, 40)
        self.assertEqual({i.key for i in sent if i.tag == 'relocate' and i.kind == 'hold'} - {'a', 'd', 'w'}, set())
        self.assertFalse(any(i.tag in ('route', 'detour', 'sprint', 'forward') for i in sent))   # 경로 걷기는 여전히 없다(U4a)
        self.assertFalse(any(k == 'retreat_start' for s, k, d in self.events))

    def test_relocation_follows_the_depth_cues_in_the_loop(self):
        # 12-05 Head U7: 같은 청록 정지 상황에서 깊이로 트인 쪽(오른쪽 d)으로 옆걸음하고, 앞이 막혔으면 w 전진 대신 옆걸음한다
        agent, sent = self.run_agent(xh=lambda k: ('cyan', False), ticks=120,
                                     cues={'front_blocked': False, 'side_open_left': 0.2, 'side_open_right': 0.9})
        starts = [d for s, k, d in self.events if k == 'relocate_start']
        self.assertGreaterEqual(len(starts), 2)
        self.assertEqual([(d['kind'], d['key'], d['src']) for d in starts[:2]], [('strafe', 'd', 'depth'), ('advance', 'w', 'alt')])
        self.assertEqual((starts[0]['side_l'], starts[0]['side_r'], starts[0]['front_blocked']), (0.2, 0.9, False))
        agent, sent = self.run_agent(xh=lambda k: ('cyan', False), ticks=120,
                                     cues={'front_blocked': True, 'side_open_left': 0.9, 'side_open_right': 0.2})
        starts = [d for s, k, d in self.events if k == 'relocate_start']
        self.assertGreaterEqual(len(starts), 2)
        self.assertEqual([(d['kind'], d['key'], d['src'], d['front_blocked']) for d in starts[:2]],
                         [('strafe', 'a', 'depth', True), ('strafe', 'a', 'depth', True)])
        self.assertNotIn('w', {i.key for i in sent if i.tag == 'relocate'})
        self.assertEqual(self.shots(sent), [])                                   # 쏘지 않는다
        agent, sent = self.run_agent(xh=lambda k: ('cyan', False), ticks=120, cues={})
        starts = [d for s, k, d in self.events if k == 'relocate_start']
        self.assertEqual([(d['kind'], d['key'], d['src']) for d in starts[:2]], [('strafe', 'a', 'alt'), ('advance', 'w', 'alt')])   # 대조군: 신호 없음은 지금과 같다

    def test_red_crosshair_fires_and_does_not_relocate(self):
        agent, sent = self.run_agent(xh=lambda k: ('red', False), hp=lambda k: 200 if k % 20 else 150, ticks=120)
        self.assertTrue(self.shots(sent))
        self.assertFalse(any(k == 'relocate_start' for s, k, d in self.events))   # 빨강이 진척이다

    def test_red_reticle_fires_without_skull_or_chevron_after_two_observations(self):
        # 12-05 Head U5c(main-detect D2: 쏜 순간 조준선 빨강이면 0.35초 안 명중 65%): 해골·갈매기표가 없어도 조준선 빨강이 연속 2관측이면
        # 쏜다. 실제 MissionMonitor의 bb.reticle_red_streak와 task_mission 가지를 거친다. 가지를 쥐어 물러나지 않는다
        # 12-06 Head U10: 카드 fire_hold가 있어 단발 탭 대신 270 ms 누르고 150 ms 뒤에 다시 누른다
        agent, sent = self.run_agent(chevron=lambda k: False, hp=lambda k: 200, xh=lambda k: ('red', False), ticks=80)
        fired = [k for k, tick in enumerate(self.per_tick) if self.shots(tick)]
        self.assertTrue(fired)
        self.assertGreaterEqual(fired[0], 1)                                  # 첫 관측 하나로는 쏘지 않는다
        reported = [d for s, k, d in self.events if k == 'fire_reticle_red']
        self.assertEqual(len(reported), len(fired))
        self.assertTrue(all(d['streak'] >= 2 for d in reported))
        self.assertTrue(all(b - a >= 5 for a, b in zip(fired, fired[1:])))    # 틱 100 ms, 누름 300 ms + gap 150 ms
        self.assertTrue(all(i.key == 'mouse_left' and i.kind == 'hold' and i.ms == 270 for i in self.shots(sent)))
        self.assertEqual({d['reason'] for s, k, d in self.events if k == 'fire_hold'}, {'max'})
        self.assertFalse(any(k in ('fire_chevron', 'engage_start', 'relocate_start', 'retreat_start') for s, k, d in self.events))
        self.assertGreaterEqual(agent.bb.get('reticle_red_streak')['n'], 2)

    def test_red_reticle_needs_two_in_a_row_and_never_fires_on_cyan_or_unknown(self):
        for label, xh in (('single red', lambda k: ('red', False) if k == 8 else ('cyan', False)),
                          ('alternating', lambda k: ('red', False) if k % 2 else ('cyan', False)),
                          ('cyan', lambda k: ('cyan', False)), ('unknown', lambda k: ('unknown', False))):
            with self.subTest(label):
                agent, sent = self.run_agent(chevron=lambda k: False, hp=lambda k: 200, xh=xh, ticks=60)
                self.assertEqual(self.shots(sent), [])
                self.assertFalse(any(k == 'fire_reticle_red' for s, k, d in self.events))

    def test_red_reticle_never_fires_when_combat_is_off_or_hp_is_zero(self):
        for combat in (False, None, 1):
            agent, sent = self.run_agent(combat=combat, chevron=lambda k: False, hp=lambda k: 200, xh=lambda k: ('red', False))
            self.assertEqual([i for i in sent if i.key in MOUSE_KEYS], [], combat)
            self.assertFalse(any(k == 'fire_reticle_red' for s, k, d in self.events))
        hp = lambda k: 200 if k < 10 else (150 if k < 12 else 0)
        agent, sent = self.run_agent(chevron=lambda k: False, hp=hp, xh=lambda k: ('red', False), ticks=60)
        fired = [k for k, tick in enumerate(self.per_tick) if self.shots(tick)]
        self.assertTrue(fired)                                                # 살아 있는 동안은 쏜다
        self.assertLessEqual(max(fired), 11)                                  # 확정 체력 0 관측(12)부터 발사 탭 없음

    def test_cyan_after_a_hit_marker_never_fires_even_right_after_red(self):
        # 48차 20261205-204831: 밴 차체 불꽃의 명중 X 오인으로 유예가 늘어 청록에서 16발을 쐈다. 빨강·명중 직후여도 청록이면 쏘지 않는다
        # (빨강인 8번째 관측 근처까지만 쏠 수 있고, 청록으로 돌아온 뒤에는 유예 없이 그친다)
        agent, sent = self.run_agent(xh=lambda k: ('red', False) if k == 8 else ('cyan', False), ticks=60)
        times = [i for i, tick in enumerate(self.per_tick) for x in tick if x.tag == 'fire']
        self.assertLessEqual(max(times, default=0), 8 + 3)

    def test_cyan_relocation_never_when_combat_off_or_dying(self):
        for combat in (False, None):
            agent, sent = self.run_agent(combat=combat, xh=lambda k: ('cyan', False), ticks=80)
            self.assertFalse(any(i.tag == 'relocate' for i in sent), combat)
        agent, sent = self.run_agent(hp=lambda k: 200 if k < 10 else (150 if k == 10 else 0), xh=lambda k: ('cyan', False),
                                     ticks=80)
        self.assertIs(agent.bb.get('hp_dead'), True)
        self.assertFalse(any(i.tag == 'relocate' for i in sent))             # 11번째 관측부터 체력 0(죽는 중): 3초가 지나도 옮기지 않는다

    def test_no_hit_never_fires(self):
        agent, sent = self.run_agent(hp=lambda k: 200)
        self.assertEqual(self.shots(sent), [])
        self.assertFalse(any(k == 'fire_chevron' for s, k, d in self.events))

    def test_combat_off_never_uses_a_mouse_key(self):
        for combat in (False, None, 1):
            agent, sent = self.run_agent(combat=combat)
            self.assertEqual([i for i in sent if i.key in MOUSE_KEYS], [], combat)

    def test_hp_zero_after_a_hit_never_fires(self):
        # 맞은 바로 뒤 확정 체력 0(죽는 화면)에 갈매기표가 보여도 쏘지 않는다(12-05 Head: hp == 0이면 닫기)
        agent, sent = self.run_agent(hp=lambda k: 200 if k < 10 else (150 if k == 10 else 0), chevron=lambda k: k > 10, ticks=60)
        self.assertEqual(self.shots(sent), [])
        self.assertIs(agent.bb.get('hp_dead'), True)
        agent, sent = self.run_agent(hp=lambda k: 200 if k < 10 else 150, chevron=lambda k: k > 10, ticks=60)
        self.assertTrue(self.shots(sent))                                   # 대조: 체력만 150이면 같은 시점에 쏜다

    def test_hp_jitter_within_tol_is_not_a_hit(self):
        # 150 -> 148(읽기 흔들림 tol 3 안)은 피격이 아니다(리뷰 P2-2)
        agent, sent = self.run_agent(hp=lambda k: 150 if k < 10 else 148)
        self.assertEqual(self.shots(sent), [])
        self.assertIsNone(agent.bb.get('hit_ns'))

    def test_jumping_chevron_never_fires(self):
        # 같은 자리 연속 2관측이 아니면(관측마다 40 px 넘게 뛴다) 실제 MissionMonitor 추적으로도 쏘지 않는다
        agent, sent = self.run_agent(x=lambda k: 0.47 if k % 2 else 0.53)
        self.assertEqual(self.shots(sent), [])

    def test_skull_takes_over_a_chevron_engagement_without_release_or_yield(self):
        # 갈매기표 교전 중 해골이 보이면 해골 교전이 넘겨받는다. 멈춘 갈매기표 잎이 해골 탭 뒤에 release·양보를 쓰지 않는다(리뷰 P2-3)
        agent, sent = self.run_agent(skull=lambda k: k >= 20, ticks=40)
        self.assertTrue(any(k == 'fire_chevron' for s, k, d in self.events))
        handover = self.per_tick[20] + self.per_tick[21]
        self.assertFalse(any(i.kind == 'release' for i in handover))
        self.assertEqual([d['reason'] for s, k, d in self.events if k == 'engage_end'], ['halted'])   # 갈매기표 잎만 끝났다
        state = agent.bb.get('combat_engage')
        self.assertEqual((state['reason'], state['yield_until_ns']), ('', None))   # 상태는 해골 잎의 것(멈춘 잎이 덮지 않음)
        self.assertIsNotNone(state['chevron_seen_ns'])
        later = [k for k, tick in enumerate(self.per_tick) if k > 20 and self.shots(tick)]
        self.assertTrue(later)                                              # 해골 교전이 양보에 막히지 않고 쏜다
        self.assertLessEqual(min(later), 23)

    def test_fire_stops_three_seconds_after_the_last_hit(self):
        # 피격은 10번째 관측(1.0초) 한 번뿐이다. 그 뒤 3초(30틱)가 지나면 갈매기표가 계속 보여도 쏘지 않는다
        agent, sent = self.run_agent(ticks=120)
        fire_ticks = [k for k, tick in enumerate(self.per_tick) if self.shots(tick)]
        self.assertTrue(fire_ticks)
        self.assertGreaterEqual(min(fire_ticks), 10)
        self.assertLessEqual(max(fire_ticks), 10 + 31)


class StealthAgentLoopTest(unittest.TestCase):
    """Agent.tick 전체로 돈다(전투 없음, 경로가 정면). 12-05 Head(H): 은신 중이면 목숨마다 C를 한 번 탭하고 달리기 없이 걷는다.
    카드는 deaths 0(첫 목숨부터)이다. 은신 없는 기준은 deaths를 2로 돌려 본다."""

    def run_agent(self, stealthy, ticks=60):
        def fake(image):
            return {'combat': False, 'enemy_seen': False, 'enemy_count': 0, 'route_visible': True, 'route_bearing': 0.0,
                    'marker_seen': True, 'marker_bearing': 0.0, 'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.4}
        self.events = []
        agent = build_agent('cyberpunk2077', extra_signals=[fake], emit=lambda src, kind, data: self.events.append((src, kind, data)))
        if not stealthy:                                # deaths 2였을 때: 진 전투 없이는 꺼져 있다(StealthMode 규칙은 test_mission_stealth)
            agent.stealth._need = 2
        game, clock = agent.source, agent.clock
        sent = []
        for _ in range(ticks):
            n = len(game.intents)
            agent.tick()
            clock.advance(100)
            game.step()
            sent += game.intents[n:]
        return agent, sent

    def test_no_stealth_section_no_crouch_branch(self):
        spec = {k: v for k, v in GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json').mission().items() if k != 'stealth'}
        self.assertNotIn('mission_crouch', names(mission_library(FakeCard(spec))['task_mission']['children']))

    def test_baseline_sprints_along_the_route(self):
        agent, sent = self.run_agent(False)
        self.assertIsNone(agent.bb.get('route_hidden_since_ns'))           # 경로가 보이는 동안 감시자가 비워 둔다(12-05 B)
        self.assertIsNotNone(agent.route_hidden)
        self.assertTrue(any(i.kind == 'hold' and i.key == 'shift' for i in sent))
        self.assertEqual([i for i in sent if i.kind == 'tap'], [])

    def test_stealth_taps_crouch_once_and_walks_without_sprint(self):
        agent, sent = self.run_agent(True)
        self.assertEqual([(i.key, i.ms, i.tag) for i in sent if i.kind == 'tap'], [('c', 150, 'crouch')])
        self.assertEqual([(d['life'], d['reason']) for s, k, d in self.events if k == 'crouch_tap'], [(1, 'first')])
        self.assertEqual([d['deaths'] for s, k, d in self.events if k == 'stealth_on'], [0])   # 카드 deaths 0: 첫 틱에 켠다
        self.assertFalse(any(i.kind in ('hold', 'tap') and i.key == 'shift' for i in sent))
        self.assertTrue(any(i.kind == 'hold' and i.key == 'w' and i.tag == 'forward' for i in sent))   # 경로 따라가기는 그대로
        stats = agent.report()['stealth']
        self.assertGreater(stats['dropped'], 0)
        self.assertTrue(stats['active'])


class OtherCardsTest(unittest.TestCase):
    def check(self, name: str) -> None:
        card, game_trees = game_files(name)
        agent = build_agent(name)
        expected = dict(trees.core_library(card))
        expected.update(game_trees.get('library') or {})
        self.assertEqual(set(agent.library), set(expected))                 # 미션 서브트리가 라이브러리에 끼지 않았다
        spec = trees.build_root(card, agent.library, None, game_trees.get('tasks'))
        self.assertEqual(spec, trees.build_root(card, expected, None, game_trees.get('tasks')))
        self.assertEqual(mission_names(spec), set())
        self.assertIsNone(agent.mission)
        self.assertIsNone(agent.report()['mission'])
        self.assertIsNone(agent.dist_bias)
        self.assertIsNone(agent.report()['dist_bias'])
        self.assertIsNone(agent.loop_heading)
        self.assertIsNone(agent.report()['loop_heading'])
        self.assertIsNone(agent.talk_hold)
        self.assertIsNone(agent.report()['talk_hold'])
        self.assertIsNone(agent.damage_reflex)
        self.assertIsNone(agent.report()['damage_reflex'])
        self.assertIsNone(agent.route_hidden)                               # mission.marker가 없으면 경로 숨김 감시도 없다
        self.assertEqual(mission_library(card), {})

    def test_arena(self):
        self.check('arena')

    def test_unload(self):
        self.check('unload')


class MissionLibraryTest(unittest.TestCase):
    PROMPT = {'min_chars': 3}
    MARKER = {'align_deg': 30, 'turn_gain': 0.8, 'forward_ms': 700}
    CHOICE = {'cooldown_ms': 1500}

    @classmethod
    def setUpClass(cls) -> None:
        cls.cyber = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        cls.registry = default_registry()
        for register in (register_runtime_leaves, register_skill_leaves, register_route_leaves,
                         register_mission_leaves, register_marker_leaves, register_combat_leaves,
                         register_dist_leaves):
            register(cls.registry)

    def library(self, **spec) -> dict:
        lib = dict(trees.core_library(self.cyber))
        lib.update(mission_library(FakeCard(spec)))
        return lib

    def assert_valid(self, lib: dict) -> None:
        for name in ('task_mission', 'mission_dialog'):
            if name in lib:
                self.assertEqual(validate_tree(lib[name], self.registry, lib), [], name)

    def test_no_mission_section_gives_empty_library(self):
        self.assertEqual(mission_library(FakeCard(None)), {})
        self.assertEqual(mission_library(object()), {})

    def test_prompt_and_marker_make_two_branches(self):
        lib = self.library(prompt=self.PROMPT, marker=self.MARKER)
        self.assertEqual(names(lib['task_mission']['children']), ['mission_prompt', 'mission_marker'])
        self.assertNotIn('mission_dialog', lib)
        self.assert_valid(lib)

    def test_prompt_only_and_marker_only(self):
        only_prompt = self.library(prompt=self.PROMPT)
        self.assertEqual(names(only_prompt['task_mission']['children']), ['mission_prompt'])
        only_marker = self.library(marker=self.MARKER)
        self.assertEqual(names(only_marker['task_mission']['children']), ['mission_marker'])
        self.assert_valid(only_prompt)
        self.assert_valid(only_marker)

    def test_cue_m_adds_the_key_box_branch_after_mission_prompt(self):
        lib = self.library(prompt=dict(self.PROMPT, cue_m=50), marker=self.MARKER)
        children = lib['task_mission']['children']
        self.assertEqual(names(children), ['mission_prompt', 'mission_prompt_cue', 'mission_marker'])
        self.assertEqual(children[1], trees.guard('mission_prompt_cue', trees.cond('prompt_cue_near'),
                                                  trees.timeout(5000, trees.act('press_prompt_cue'))))
        self.assert_valid(lib)

    def test_talk_hold_branch_stands_still_after_the_prompt_branches(self):
        lib = self.library(prompt=dict(self.PROMPT, cue_m=50), marker=self.MARKER, talk_hold={'idle_ms': 20000})
        children = lib['task_mission']['children']
        self.assertEqual(names(children), ['mission_prompt', 'mission_prompt_cue', 'mission_talk_hold', 'mission_marker'])
        self.assertEqual(children[2], trees.guard('mission_talk_hold', trees.cond('bb_true', path='talk_hold.active'),
                                                  trees.act('noop')))
        self.assert_valid(lib)
        self.assertEqual(names(self.library(talk_hold={})['task_mission']['children']), ['mission_talk_hold'])

    def test_damage_branch_follows_combat_and_precedes_prompt_and_talk_hold(self):
        dmg = {'back_ms': 1500, 'forward_ms': 2500, 'refractory_ms': 6000}
        lib = self.library(combat={'fire_key': 'mouse_left'}, prompt=self.PROMPT, talk_hold={'idle_ms': 20000}, damage=dmg)
        children = lib['task_mission']['children']
        self.assertEqual(names(children), ['mission_pitch', 'mission_combat', 'mission_damage', 'mission_prompt',
                                           'mission_talk_hold'])
        self.assertEqual(children[2], trees.guard('mission_damage', trees.cond('bb_true', path='damage_reflex.active'), trees.timeout(
            5500, trees.seq('damage_reflex', trees.act('hold_control', name='back', ms=1500),
                            trees.act('turn_away', min_deg=150, max_deg=180), trees.act('wait', ms=1000),
                            trees.act('hold_control', name='forward', ms=2500)))))
        self.assert_valid(lib)

    def test_retreat_adds_draw_before_and_retreat_and_hold_after_combat(self):
        lib = self.library(combat={'fire_key': 'mouse_left'}, prompt=self.PROMPT,
                           retreat={'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3})
        children = lib['task_mission']['children']
        self.assertEqual(names(children), ['mission_pitch', 'mission_draw', 'mission_combat', 'mission_retreat',
                                           'mission_combat_hold', 'mission_prompt'])
        self.assertEqual(children[1], trees.guard('mission_draw', trees.cond('weapon_draw_pending'), trees.act('draw_weapon')))
        self.assertEqual(children[3], trees.guard('mission_retreat', trees.cond('retreat_ready'),
                                                  trees.timeout(5500, trees.act('combat_retreat'))))
        self.assertEqual(children[4], trees.guard('mission_combat_hold', trees.cond('combat_hold_ready'), trees.act('noop')))
        self.assert_valid(lib)

    def test_cover_branch_only_with_enemy_marker_cover_and_gated_by_combat_on(self):
        # 12-05 Head U2: 갈매기표 없는 마름모 쪽으로 돌기. 카드에 perception.enemy_marker.cover가 있을 때만, 교전과 물러나기 사이
        class MarkerCard(FakeCard):
            def __init__(self, spec, marker):
                super().__init__(spec)
                self._marker = marker

            def enemy_marker(self):
                return self._marker

        retreat = {'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3}
        for marker in (None, {'hfov_deg': 80}, {'hfov_deg': 80, 'cover': None}):
            lib = mission_library(MarkerCard({'combat': {'fire_key': 'mouse_left'}, 'retreat': retreat}, marker))
            self.assertNotIn('mission_cover', names(lib['task_mission']['children']), marker)
        cover = {'hfov_deg': 80, 'cover': {'w_px': [16, 18]}}
        lib = dict(trees.core_library(self.cyber))
        lib.update(mission_library(MarkerCard({'combat': {'fire_key': 'mouse_left'}, 'retreat': retreat}, cover)))
        children = lib['task_mission']['children']
        self.assertEqual(names(children), ['mission_pitch', 'mission_draw', 'mission_combat', 'mission_cover', 'mission_retreat',
                                           'mission_combat_hold'])
        self.assertEqual(children[3], trees.guard('mission_cover', trees.seq('cover_turn_guard', trees.cond('combat_on'),
                                                                             trees.cond('cover_turn_ready')),
                                                  trees.act('turn_to_cover')))
        self.assert_valid(lib)
        lib = mission_library(MarkerCard({'combat': {'fire_key': 'mouse_left'}}, cover))       # 물러나기 절이 없으면 조건 하나
        self.assertEqual(lib['task_mission']['children'][2],
                         trees.guard('mission_cover', trees.cond('cover_turn_ready'), trees.act('turn_to_cover')))

    def test_chevron_branch_only_with_enemy_marker_lone_chevron_right_after_combat(self):
        # 12-05 Head U3: 고립 갈매기표 교전. 카드에 perception.enemy_marker.lone_chevron이 있을 때만, 해골 교전 바로 뒤
        class MarkerCard(FakeCard):
            def __init__(self, spec, marker):
                super().__init__(spec)
                self._marker = marker

            def enemy_marker(self):
                return self._marker

        retreat = {'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3}
        for marker in (None, {'hfov_deg': 80}, {'hfov_deg': 80, 'lone_chevron': None}):
            lib = mission_library(MarkerCard({'combat': {'fire_key': 'mouse_left'}, 'retreat': retreat}, marker))
            self.assertNotIn('mission_chevron', names(lib['task_mission']['children']), marker)
        lib = dict(trees.core_library(self.cyber))
        lib.update(mission_library(MarkerCard({'combat': {'fire_key': 'mouse_left', 'engage_ms': 1500}, 'retreat': retreat},
                                              {'hfov_deg': 80, 'lone_chevron': {'w_px': [5, 10]}})))
        children = lib['task_mission']['children']
        self.assertEqual(names(children), ['mission_pitch', 'mission_draw', 'mission_combat', 'mission_chevron', 'mission_retreat',
                                           'mission_combat_hold'])
        self.assertEqual(children[3], trees.guard('mission_chevron', trees.cond('chevron_engageable'),
                                                  trees.timeout(2000, trees.act('engage_chevron'))))
        self.assert_valid(lib)

    def test_reticle_red_branch_only_with_the_clause_between_chevron_and_cover(self):
        # 12-05 Head U5c: 조준선 빨강 발사. 카드 mission.combat.reticle_red가 있을 때만, 갈매기표 교전 뒤·엄폐물 돌기 앞
        class MarkerCard(FakeCard):
            def __init__(self, spec, marker):
                super().__init__(spec)
                self._marker = marker

            def enemy_marker(self):
                return self._marker

        retreat = {'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3}
        marker = {'hfov_deg': 80, 'lone_chevron': {'w_px': [5, 10]}, 'cover': {'w_px': [16, 18]}}
        for combat in ({'fire_key': 'mouse_left'}, {'fire_key': 'mouse_left', 'reticle_red': None}):   # 절이 없거나 null이면 가지가 없다
            lib = mission_library(MarkerCard({'combat': combat, 'retreat': retreat}, marker))
            self.assertNotIn('mission_reticle_red', names(lib['task_mission']['children']))
        spec = {'combat': {'fire_key': 'mouse_left', 'reticle_red': {'streak': 2}}, 'retreat': retreat}
        lib = dict(trees.core_library(self.cyber))
        lib.update(mission_library(MarkerCard(spec, marker)))
        children = lib['task_mission']['children']
        self.assertEqual(names(children), ['mission_pitch', 'mission_draw', 'mission_combat', 'mission_chevron',
                                           'mission_reticle_red', 'mission_cover', 'mission_retreat', 'mission_combat_hold'])
        self.assertEqual(children[4], trees.guard('mission_reticle_red', trees.cond('reticle_red_ready'),
                                                  trees.act('fire_reticle_red')))
        self.assert_valid(lib)
        for bare in ({'hfov_deg': 80}, None):                                  # 갈매기표·마름모가 없어도 교전 바로 뒤에 선다
            lib = dict(trees.core_library(self.cyber))
            lib.update(mission_library(MarkerCard({'combat': {'fire_key': 'mouse_left', 'reticle_red': {}}}, bare)))
            self.assertEqual(names(lib['task_mission']['children']), ['mission_pitch', 'mission_combat', 'mission_reticle_red'])
            self.assert_valid(lib)

    def test_hit_turn_branches_only_with_the_clause_right_after_reticle_red(self):
        # 12-05 Head U4b: 맞은 쪽으로 돌기·서기. 카드 mission.combat.hit_turn이 있을 때만, 조준선 빨강(없으면 갈매기표·해골 교전) 바로 뒤
        class MarkerCard(FakeCard):
            def enemy_marker(self):
                return {'hfov_deg': 80, 'lone_chevron': {'w_px': [5, 10]}, 'cover': {'w_px': [16, 18]}}

        retreat = {'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3}
        for combat in ({'fire_key': 'mouse_left'}, {'fire_key': 'mouse_left', 'hit_turn': None}):   # 절이 없거나 null이면 가지가 없다
            lib = mission_library(MarkerCard({'combat': combat, 'retreat': retreat}))
            self.assertFalse({'mission_hit_turn', 'mission_hit_hold'} & set(names(lib['task_mission']['children'])))
        spec = {'combat': {'fire_key': 'mouse_left', 'reticle_red': {}, 'hit_turn': {'min_deg': 60}}, 'retreat': retreat}
        lib = dict(trees.core_library(self.cyber))
        lib.update(mission_library(MarkerCard(spec)))
        children = lib['task_mission']['children']
        self.assertEqual(names(children), ['mission_pitch', 'mission_draw', 'mission_combat', 'mission_chevron',
                                           'mission_reticle_red', 'mission_hit_turn', 'mission_hit_hold', 'mission_cover',
                                           'mission_retreat', 'mission_combat_hold'])
        self.assertEqual(children[5], trees.guard('mission_hit_turn', trees.cond('hit_turn_ready'), trees.act('turn_to_hit')))
        self.assertEqual(children[6], trees.guard('mission_hit_hold', trees.cond('hit_turn_holding'), trees.act('noop')))
        self.assert_valid(lib)
        spec = {'combat': {'fire_key': 'mouse_left', 'hit_turn': {}}}                       # 조준선 빨강·물러나기 없이도 교전 바로 뒤에 선다
        lib = dict(trees.core_library(self.cyber))
        lib.update(mission_library(FakeCard(spec)))
        self.assertEqual(names(lib['task_mission']['children']),
                         ['mission_pitch', 'mission_combat', 'mission_hit_turn', 'mission_hit_hold'])
        self.assert_valid(lib)

    def test_choice_adds_mission_dialog_and_denied_branch_needs_prompt(self):
        with_prompt = self.library(prompt=self.PROMPT, choice=self.CHOICE)
        self.assertEqual(names(with_prompt['mission_dialog']['children'])[:2], ['dialog_denied', 'choice_repeated'])
        without_prompt = self.library(choice=self.CHOICE)
        self.assertNotIn('dialog_denied', names(without_prompt['mission_dialog']['children']))
        self.assertEqual(names(without_prompt['mission_dialog']['children'])[0], 'choice_repeated')
        self.assert_valid(with_prompt)
        self.assert_valid(without_prompt)

    def test_combat_branch_comes_first_and_is_valid(self):
        lib = self.library(combat={'fire_key': 'mouse_left', 'engage_ms': 1500}, prompt=self.PROMPT, marker=self.MARKER)
        children = lib['task_mission']['children']
        self.assertEqual(names(children), ['mission_pitch', 'mission_combat', 'mission_prompt', 'mission_marker'])
        self.assertEqual(children[0], trees.guard('mission_pitch', trees.cond('pitch_restore_pending'),
                                                  trees.act('restore_pitch')))
        self.assert_valid(lib)
        only = self.library(combat={'fire_key': 'mouse_left'})
        self.assertEqual(names(only['task_mission']['children']), ['mission_pitch', 'mission_combat'])
        self.assert_valid(only)

    def test_marker_guard_has_marker_near_only_when_near_m_is_set(self):
        def has_near(lib) -> bool:
            seq_node = lib['task_mission']['children'][0]['children'][0]
            self.assertEqual(seq_node['name'], 'no_route_marker')
            return trees.cond('marker_near') in seq_node['children']

        plain = self.library(marker=self.MARKER)
        self.assertFalse(has_near(plain))
        self.assertEqual(len(plain['task_mission']['children'][0]['children'][0]['children']), 2)    # 예전 트리 그대로
        self.assertEqual(plain['task_mission']['children'][0]['children'][0]['children'][0], trees.cond('route_hidden'))   # 12-05 Head B: 1초 넘게 안 보일 때만
        gated = self.library(marker=dict(self.MARKER, near_m=50))
        self.assertTrue(has_near(gated))
        self.assertEqual(gated['task_mission']['children'][0]['children'][0]['children'][2], trees.cond('marker_near'))
        self.assert_valid(plain)
        self.assert_valid(gated)

    def test_quest_only_has_no_branch_and_task_mission_fails_so_route_takes_over(self):
        lib = self.library(quest={'roi': 'quest'})
        children = lib['task_mission']['children']
        self.assertEqual(children, [trees.cond('bb_true', path='mission_never')])
        self.assert_valid(lib)
        node = load_tree(lib['task_mission'], self.registry, lib)
        bb = Blackboard({'blocked': False})
        ctx = TickContext(bb, bb.snapshot(), 1_000_000_000, None, null_emit, {})
        self.assertIs(node.tick(ctx), Status.FAILURE)


class SignalWiringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.agent = build_agent('cyberpunk2077')

    @staticmethod
    def run_signals(agent: Agent, image: np.ndarray) -> dict:
        """FastPerception이 프레임 하나에 하는 것처럼 extra_signals를 앞에서부터 불러 합친다."""
        out: dict = {}
        for fn in agent.perception._extra:
            out.update(fn(image))
        return out

    @staticmethod
    def blank() -> np.ndarray:
        return np.zeros((720, 1280, 3), np.uint8)

    def test_marker_signal_sees_a_yellow_disc_with_a_dark_bar(self):
        agent = build_agent('cyberpunk2077')
        self.assertFalse(self.run_signals(agent, self.blank())['marker_seen'])
        img = self.blank()
        cv2.circle(img, (640, 500), 8, (255, 220, 0), -1)
        img[497:504, 639:642] = 0        # 카드의 min_hole 0.12 때문에 막대 너비 3픽셀(1픽셀은 구멍 점수 0.06이라 거른다)
        signals = self.run_signals(agent, img)
        self.assertIs(signals['marker_seen'], True)
        self.assertAlmostEqual(signals['marker_x'], 0.5, delta=0.01)
        self.assertAlmostEqual(signals['marker_y'], 500 / 720, delta=0.01)

    def test_hp_number_signal_reads_the_hud_digits(self):
        # 12-05(F): 체력 막대 오른쪽 빨간 숫자(1280 기준 x 254부터, y 39)를 카드의 숫자 템플릿으로 읽는다
        from agent.perception.hp_number import NARROW, WIDE, load_digits
        agent = build_agent('cyberpunk2077')
        digits = load_digits(agent.card.hp_number()['template'], agent.card.base_dir)
        img = self.blank()
        x = 254
        for ch in '78':
            w = NARROW if ch == '1' else WIDE
            m = digits[int(ch)][:, :w] > 0.5
            img[39:39 + m.shape[0], x:x + w][m] = (235, 80, 80)
            x += w + 1
        first, second = self.run_signals(agent, img), self.run_signals(agent, img)
        self.assertEqual((first['hp_read'], first['hp']), (78, None))
        self.assertEqual((second['hp'], second['hp_frac']), (78, 0.39))
        self.assertIsNone(self.run_signals(agent, self.blank())['hp_read'])

    def test_combat_signal_needs_three_red_frames(self):
        agent = build_agent('cyberpunk2077')
        img = self.blank()
        x0, y0, x1, y1 = int(0.855 * 1280), int(0.235 * 720), int(0.965 * 1280), int(0.27 * 720)
        img[y0:y1, x0:x1] = (255, 30, 30)
        seen = [self.run_signals(agent, img)['combat'] for _ in range(3)]
        self.assertEqual(seen, [False, False, True])
        self.assertIs(self.run_signals(agent, self.blank())['combat'], True)      # 꺼지는 데는 10프레임이 든다

    def test_black_frame_has_neither(self):
        agent = build_agent('cyberpunk2077')
        signals = self.run_signals(agent, self.blank())
        self.assertIs(signals['marker_seen'], False)
        self.assertIs(signals['combat'], False)
        self.assertIs(signals['enemy_seen'], False)

    def test_talk_sub_signal_needs_red_name_and_cyan_text_for_three_frames(self):
        agent = build_agent('cyberpunk2077')
        img = self.blank()
        img[655:672, 500:540] = (230, 40, 40)                 # 화자 이름(빨강)
        img[655:672, 550:760] = (40, 220, 230)                # 대사(청록)
        self.assertEqual([self.run_signals(agent, img)['talk_sub'] for _ in range(3)], [False, False, True])
        only_cyan = self.blank()
        only_cyan[655:672, 550:760] = (40, 220, 230)          # 청록 연석 줄무늬 같은 것만으로는 아니다
        agent2 = build_agent('cyberpunk2077')
        self.assertEqual([self.run_signals(agent2, only_cyan)['talk_sub'] for _ in range(4)], [False] * 4)

    def test_hp_bar_signal_needs_three_red_frames(self):
        agent = build_agent('cyberpunk2077')
        img = self.blank()
        img[34:47, 66:240] = (230, 30, 30)                    # 왼쪽 위 체력 막대
        self.assertEqual([self.run_signals(agent, img)['hp_bar'] for _ in range(3)], [False, False, True])

    def test_burn_cue_signal_sees_the_flame_icon(self):
        agent = build_agent('cyberpunk2077')
        self.assertIs(self.run_signals(agent, self.blank())['burn_cue'], False)
        icon = cv2.cvtColor(cv2.imread(str(GAMES / 'cyberpunk2077' / 'templates' / 'burn_status.png')), cv2.COLOR_BGR2RGB)
        img = self.blank()
        img[40:40 + icon.shape[0], 300:300 + icon.shape[1]] = icon
        self.assertIs(self.run_signals(agent, img)['burn_cue'], True)

    def test_enemy_signal_sees_a_skull_with_a_chevron(self):
        agent = build_agent('cyberpunk2077')
        img = np.full((720, 1280, 3), 90, np.uint8)
        img[294:306, 635:645] = (255, 20, 20)                 # 해골 10x12, 눈구멍 둘(채움 0.8, 카드 fill 0.55~0.92)
        img[297:300, 636:640] = 0
        img[297:300, 640:644] = 0
        for i in range(4):                                     # 갈매기표 'v' 약 8x4, 해골 중심 20 px 아래
            img[318 + i, 636 + i:638 + i] = (255, 20, 20)
            img[318 + i, 642 - i:644 - i] = (255, 20, 20)
        signals = self.run_signals(agent, img)
        self.assertIs(signals['enemy_seen'], True)
        self.assertAlmostEqual(signals['enemy_x'], 0.5, delta=0.01)


class CombatFireGateTest(unittest.TestCase):
    """사이버펑크 카드와 Agent가 만든 task_mission을 직접 돌린다. 전투 신호가 꺼져 있으면 적이 조준선 한가운데 있어도 쏘지 않는다."""

    MS = 1_000_000

    @classmethod
    def setUpClass(cls) -> None:
        cls.agent = build_agent('cyberpunk2077')

    def run_ticks(self, combat, n=40) -> list:
        lib, registry = self.agent.library, self.agent.registry
        node = load_tree(lib['task_mission'], registry, lib)
        sent = []

        class Act:
            last_look_ns = None

            def send(self, intent):
                sent.append(intent)
                return True

        act = Act()
        bb = Blackboard({'blocked': False, 'belief': Belief('gameplay', 'gameplay', 0, 1, 1.0)})
        for i in range(1, n + 1):
            now = i * 100 * self.MS
            bb.set('obs', Observation(now, i, 'gameplay', 1.0, {
                'combat': combat, 'enemy_seen': True, 'enemy_count': 1, 'enemy_x': 0.5, 'enemy_y': 0.45,
                'enemy_yaw': 0.0, 'enemy_pitch': 0.0, 'route_visible': True, 'marker_seen': False}))
            node.tick(TickContext(bb, bb.snapshot(), now, act, null_emit, {'card': self.agent.card}))
        return sent

    def test_no_fire_when_combat_is_off(self):
        for combat in (False, None, 1, 'True'):
            sent = self.run_ticks(combat)
            self.assertEqual([s for s in sent if s.key in MOUSE_KEYS], [], combat)

    def test_fires_when_combat_is_on_and_enemy_is_centred(self):
        taps = [s for s in self.run_ticks(True) if s.kind == 'tap']
        self.assertTrue(taps)
        self.assertTrue(all(s.key == 'mouse_left' and s.tag == 'fire' for s in taps))

    def pending_tick(self, age, state='gameplay', pending=35):
        """못 되돌린 세로 회전이 남은 bb로 task_mission을 한 틱 돌린다. 전투 신호는 꺼져 있다."""
        lib, registry = self.agent.library, self.agent.registry
        node = load_tree(lib['task_mission'], registry, lib)
        sent = []

        class Act:
            last_look_ns = None

            def send(self, intent):
                sent.append(intent)
                return True

        now = 100 * self.MS
        bb = Blackboard({'blocked': False, 'belief': Belief(state, state, 0, 1, 1.0), 'frame_age_ms': age,
                         'combat_engage': {'last_seen_ns': None, 'yield_until_ns': None, 'shots': 0, 'reason': 'combat_off',
                                           'pitch_pending_units': pending}})
        bb.set('obs', Observation(now, 1, state, 1.0, {'combat': False, 'enemy_seen': False, 'route_visible': True,
                                                         'marker_seen': False}))
        status = node.tick(TickContext(bb, bb.snapshot(), now, Act(), null_emit, {'card': self.agent.card}))
        return status, sent, bb.get('combat_engage')

    def test_task_mission_restores_pending_pitch_first_with_no_mouse_key(self):
        status, sent, state = self.pending_tick(age=0)
        self.assertIs(status, Status.SUCCESS)
        self.assertEqual([(s.kind, s.dx, s.dy) for s in sent], [('move', 0, -35)])
        self.assertEqual([s for s in sent if s.key in MOUSE_KEYS], [])
        self.assertEqual(state['pitch_pending_units'], 0)

    def test_task_mission_does_not_restore_when_blind_or_outside_gameplay(self):
        for age, state in ((500, 'gameplay'), (None, 'gameplay'), (0, 'menu')):
            status, sent, bb_state = self.pending_tick(age=age, state=state)
            self.assertEqual(sent, [], (age, state))
            self.assertEqual(bb_state['pitch_pending_units'], 35, (age, state))



class CombatAgentLoopTest(unittest.TestCase):
    """Agent.tick 전체(루트의 모든 가지, 가상 게임)로 돈다. 전투·적 신호는 extra_signals로 덮어 넣는다(카드 신호 뒤에 합쳐진다).
    경로가 안 보이고 마커가 정면이라 쏘지 않을 때는 steer_to_marker가 전진한다."""

    @staticmethod
    def run_agent(combat, ticks=100, **extra) -> list:
        k = [0]

        def fake(image):                                # extra 값이 함수면 관측 번호로 부른다
            k[0] += 1
            return {'combat': combat, 'enemy_seen': True, 'enemy_count': 1, 'enemy_x': 0.5, 'enemy_y': 0.45,
                    'enemy_yaw': 0.0, 'enemy_pitch': 0.0, 'route_visible': False, 'marker_seen': True,
                    'marker_bearing': 0.0, 'marker_edge': 'none', 'marker_x': 0.5, 'marker_y': 0.4,
                    **{n: v(k[0] - 1) if callable(v) else v for n, v in extra.items()}}
        agent = build_agent('cyberpunk2077', extra_signals=[fake])
        game, clock = agent.source, agent.clock
        per_tick = []
        for _ in range(ticks):
            n = len(game.intents)
            agent.tick()
            clock.advance(100)
            game.step()
            per_tick.append(game.intents[n:])
        return per_tick

    def test_whole_tree_never_uses_a_mouse_key_when_combat_is_off(self):
        for combat in (False, None, 1, 'True'):
            sent = [i for tick in self.run_agent(combat) for i in tick]
            self.assertEqual([i for i in sent if i.key in MOUSE_KEYS], [], combat)
            self.assertTrue(any(i.key == 'w' for i in sent), combat)          # 쏘지 않고 걷는다

    def test_hp_zero_after_a_hit_stops_firing_at_a_centred_skull(self):
        # 38차 20261205-163408 145초: HP 0 확정 뒤 죽는 화면의 빨간 글리치를 해골로 읽고 2발 쐈다. 12-05 Head: 확정 체력 0이면
        # 쏘지 않는다(1차는 카드 상태 dying). 확정이 끊기고 0 읽기만 이어지면 bb.hp_dead로 1초 뒤 닫힌다
        def taps(per_tick):
            return [k for k, tick in enumerate(per_tick) if any(i.kind == 'tap' and i.tag == 'fire' for i in tick)]
        hp = lambda k: 200 if k < 10 else (150 if k < 12 else 0)
        fired = taps(self.run_agent(True, hp=hp, hp_read=hp))
        self.assertTrue(fired)                                              # 살아 있는 동안은 쏜다
        self.assertLessEqual(max(fired), 11)                                # 확정 0 관측(12)부터 발사 탭 없음(떼기는 허용)
        hp = lambda k: 200 if k < 10 else (150 if k < 12 else None)
        fired = taps(self.run_agent(True, hp=hp, hp_read=lambda k: 200 if k < 10 else (150 if k < 12 else 0)))
        self.assertTrue([k for k in fired if k >= 12])                      # 확정 None은 0이 아니다: 계속 쏜다
        self.assertLessEqual(max(fired), 12 + 11)                           # 0 읽기 1초 넘은 뒤로는 쏘지 않는다

    def test_engagements_yield_by_standing_facing_the_enemy(self):
        # Head 12-05: 해골이 보이는 양보(yield_ms 800) 동안 물러나거나 걷지 않고 적을 본 채 선다(mission_combat_hold)
        per_tick = self.run_agent(True)
        fired = [any(i.tag == 'fire' and i.kind == 'tap' for i in tick) for tick in per_tick]
        self.assertTrue(all(i.key == 'mouse_left' for tick in per_tick for i in tick if i.key in MOUSE_KEYS))
        self.assertFalse(any(i.kind == 'hold' for tick in per_tick for i in tick))    # 걷기·달리기·물러나기 없음
        self.assertFalse(any(i.tag == 'look' for tick in per_tick for i in tick))     # 180도 돌지 않는다
        # 교전은 한 번에 engage_ms(1.5초) + Timeout 여유(0.5초)를 넘지 않고, 양보 뒤에 다시 쏜다
        runs, run = [], 0
        for f in fired + [False]:
            if f:
                run += 1
            elif run:
                runs.append(run)
                run = 0
        self.assertGreaterEqual(len(runs), 3)
        self.assertLessEqual(max(runs), 20)

if __name__ == '__main__':
    unittest.main()
