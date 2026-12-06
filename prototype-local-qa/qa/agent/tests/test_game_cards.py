"""세 게임(GTA V, 사이버펑크 2077, 언로드) 카드 시험(L3).

카드 검증기 통과에 더해, 지금 런타임이 그 카드로 실제로 만들 수 있는지(규칙 분류기, 기본 행동 서브트리, 루트 트리)와
L3 약속(지도 없음, 탐침 끔, OS 입력만, Enter·예약 키를 쓰지 않음, 금지 상태가 있으면 forbidden 처리)을 본다.
카드가 아직 없는 게임은 건너뛴다.
"""
import json
import unittest
from pathlib import Path

from agent.harness import keys
from agent.perception.classifier import build_classifier
from agent.runtime import trees
from agent.world.gamecard import GameCard, validate_card

GAMES_DIR = Path(__file__).resolve().parents[2] / 'games'
L3_GAMES = ('gta5', 'cyberpunk2077', 'unload')


def _load(game):
    path = GAMES_DIR / game / 'gamecard.json'
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def _keys_used(data):
    used = []
    for c in data['controls'].values():
        if isinstance(c, dict) and 'key' in c:
            used.append(c['key'])
    for t in data['transitions']:
        for step in t.get('macro', []):
            for kind in ('tap', 'hold'):
                if kind in step:
                    used.append(step[kind])
    return used


class L3CardTest(unittest.TestCase):
    def cards(self):
        found = [(g, d) for g in L3_GAMES if (d := _load(g)) is not None]
        if not found:
            self.skipTest('L3 카드가 아직 없다')
        return found

    def test_validator_passes(self):
        for game, data in self.cards():
            with self.subTest(game=game):
                self.assertEqual(validate_card(data), [])
                self.assertEqual(data['game'], game)

    def test_runtime_can_build_classifier_and_trees(self):
        for game, data in self.cards():
            with self.subTest(game=game):
                card = GameCard.from_dict(data, GAMES_DIR / game)   # 템플릿·kNN 경로는 카드 폴더 기준이다
                build_classifier(card)                    # 런타임과 같은 길: 규칙(템플릿 그림 읽기 포함) → kNN 자료 읽기
                library = trees.core_library(card)
                self.assertEqual(trees.missing_defaults(card, library), [])
                root = trees.build_root(card, library)
                self.assertEqual(root['type'], 'ReactiveFallback')

    def test_scope_promises(self):
        for game, data in self.cards():
            with self.subTest(game=game):
                self.assertNotIn('map', data, '지도·표지는 쓰지 않는다(92 §1)')
                self.assertEqual(data['rules']['probe']['allowed'], [], '판정 실행에서 탐침을 끈다(92 §2)')
                self.assertEqual(data.get('input', {}).get('modes', ['os']), ['os'], '세 게임 모두 OS 입력만')

    def test_keys_are_known_and_safe(self):
        for game, data in self.cards():
            with self.subTest(game=game):
                for key in _keys_used(data):
                    self.assertTrue(keys.is_known(key), f'모르는 키 {key}')
                    self.assertNotIn(key, keys.RESERVED, f'예약 키 {key}')

    def test_motion_roi_rects_are_valid(self):
        for game, data in self.cards():
            roi = (data.get('perception') or {}).get('motion_roi')
            if roi is None:
                continue
            with self.subTest(game=game):
                for r in roi.get('exclude', []):
                    self.assertEqual(len(r), 4)
                    self.assertTrue(all(0 <= c <= 1 for c in r) and r[0] < r[2] and r[1] < r[3], r)
                self.assertIn(roi.get('stat', 'mean'), ('mean', 'median'))

    def test_template_rules_have_small_rect(self):
        # 전체 화면 템플릿은 720p에서 약 15 ms라 틱 예산을 먹는다(L1 K1, 12-03)
        for game, data in self.cards():
            for name, st in data['states'].items():
                for rule in st['detect']:
                    t = rule.get('template')
                    if t is None:
                        continue
                    with self.subTest(game=game, state=name):
                        rect = t.get('rect')
                        self.assertIsNotNone(rect, '템플릿 규칙에는 rect가 있어야 한다')
                        self.assertLess((rect[2] - rect[0]) * (rect[3] - rect[1]), 0.25, 'rect는 화면의 1/4보다 작게')

    def test_forbidden_states_are_forbidden_class(self):
        for game, data in self.cards():
            card = GameCard.from_dict(data)
            for name in data['rules'].get('forbidden_states', []):
                self.assertTrue(card.is_forbidden(name))
            for name, st in data['states'].items():
                if st['class'] == 'forbidden':
                    self.assertFalse(any(t['from'] == name for t in data['transitions']),
                                     f'금지 상태 {name}에서 나가는 전이를 두지 않는다(세션을 멈춘다)')

    def test_save_load_section_leaves_forbidden_rules_alone(self):
        """save_load 절(세이브 불러오기 사전 단계)은 금지 상태·전이를 건드리지 않는다. 불러오기 목록은 여전히 금지 상태다."""
        found = [(g, d) for g, d in self.cards() if d.get('save_load') is not None]
        if not found:
            self.skipTest('save_load 절이 있는 카드가 없다')
        for game, data in found:
            with self.subTest(game=game):
                card = GameCard.from_dict(data)
                spec = card.save_load()
                forbidden = set(data['rules'].get('forbidden_states', []))
                self.assertTrue({'new_game', 'load_list', 'quit_confirm'} <= forbidden)
                self.assertEqual(card.state_class('load_list'), 'forbidden')
                self.assertTrue(card.is_forbidden('load_list'))
                for name in forbidden:      # 금지 상태에서 나가는 전이 0(위 시험)에 더해, 들어가는 전이도 없다
                    self.assertFalse(any(t['to'] == name for t in data['transitions']), name)
                for state in spec['start_states'] + spec['after_click_states']:
                    self.assertFalse(card.is_forbidden(state), state)
                    self.assertNotIn(state, ('death', 'dying', 'gameplay', 'load_list'))
                mh = spec['menu_highlight']          # 메뉴 칸 호버 확인(노란색)은 필수: 없으면 사전 단계가 칸을 확인하지 못한다
                self.assertTrue(all(lo <= hi for lo, hi in zip(mh['hsv_lo'], mh['hsv_hi'])))
                self.assertTrue(0 < mh['min_frac'] <= 1)
                self.assertEqual(spec['max_down'], 30, '사용자 12-07 허용: load_list 안·사전 단계 안의 down만, 30회 상한')
                # U3b 안전 강화 키: 클릭 직전 재확인·표본 나이·칸 위치·해상도·성공 판정이 카드에 있어야 한다
                self.assertTrue(0 < spec['limits_ms']['sample_age'] <= 1000, '표본 나이 상한이 길면 낡은 프레임으로 클릭한다')
                self.assertTrue(0 < spec['entry_y_tol'] <= 0.03)
                self.assertTrue(0 < spec['row_diff_max'] <= 0.3, '행 클릭 직전 줄 내용 비교 상한')
                self.assertTrue(spec['row_diff_max'] <= 0.026, '실측 이웃 줄 띠 차이 최소(0.026)보다 작아야 띠 비교가 이웃을 가른다')
                self.assertLess(spec['y_tol'], spec['list']['row_h'] / 12, '재확인이 커서에서 2*y_tol까지 받으니 줄 높이의 1/12 미만')
                self.assertTrue(0 < spec['title_diff_min'] <= 0.5, '성공 판정에서 제목이 사라졌다고 보는 제목 영역 차이 하한')
                for state, rects in spec['neighbor_rects'].items():       # entry_y_tol은 그 상태 칸 간격의 1/4 미만(반 칸 밀림 차단)
                    py = spec['entries'][state]['point'][1]
                    pitch = min(abs((r[1] + r[3]) / 2 - py) for r in rects)
                    self.assertLess(spec['entry_y_tol'], pitch / 4, state)
                self.assertEqual(set(spec['neighbor_rects']), set(spec['entries']))
                self.assertTrue(0 < spec['highlight']['margin'] <= 1)
                self.assertGreaterEqual(spec['after_click_reads'], 2)
                self.assertEqual(sorted(spec['frame_size']), ['h', 'tol', 'w'])
                self.assertTrue(set(spec['keys']) <= {'mouse_left', 'down', 'escape'})
                self.assertNotIn('down', _keys_used(data), '사전 단계 밖의 전이·조작에는 쓰지 않는다')
                self.assertNotIn('enter', spec['keys'])

    def test_gta_specifics(self):
        data = _load('gta5')
        if data is None:
            self.skipTest('gta5 카드 없음')
        self.assertEqual(data['build']['process'], 'GTA5_Enhanced.exe')
        self.assertIn('GTA5_Enhanced_BE.exe', data['build']['anticheat_processes'], 'BattlEye 켠 실행이면 S0가 입력을 막는다')
        self.assertNotIn('enter', _keys_used(data), 'GTA 확인 대화상자의 Enter는 Online 진입·종료로 이어질 수 있다')
        classes = {st['class'] for st in data['states'].values()}
        self.assertTrue({'gameplay', 'menu', 'dead', 'loading', 'forbidden'} <= classes)
        self.assertTrue(data['rules']['forbidden_states'])
        respawn = [t for t in data['transitions'] if t['action'] == 'wait_respawn']
        self.assertTrue(respawn and all(t['macro'] == [] for t in respawn), '사망은 입력 없이 자동 부활을 기다린다')


class CardKeysTest(unittest.TestCase):
    def test_reserved_contains_alt(self):
        # GTA 캐릭터 전환 휠(Online 칸)은 Alt다. 입력 프로세스가 막는다는 카드 노트의 전제
        self.assertIn('alt', keys.RESERVED)


if __name__ == '__main__':
    unittest.main()
