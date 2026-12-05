"""실행 사이 방치 전 Esc 한 번으로 일시정지(Head 12-05, 사이버펑크). 게임 창이 전경일 때만 Esc(스캔 0x01)를 한 번 누르고 뗀다.

보내는 조건은 둘 중 하나다. 보내기 직전 프레임은 1초 안의 것이어야 한다.
1. 평상 gameplay: 미니맵 청록 비율 CYAN_MIN 이상이고 빨강 비율 RED_MAX 미만(35차 뒤 Head 조건).
2. HOSTILE 구역 예외(Head 12-06): 최근 WINDOW_S초의 프레임이 모두
   - 카드 분류가 gameplay,
   - 미니맵 아래 띠 글자가 "AREA: HOSTILE"(템플릿 일치, "COMBAT"과 구별)이거나, 글자를 못 읽었어도 아래를 모두 만족:
     카드 전투 신호 꺼짐, 띠 빨강 비율이 BAND_MIN~BAND_MAX(COMBAT 띠는 더 진하다), HOSTILE 점수가 DIM_MIN 이상이고
     COMBAT 점수보다 DIM_MARGIN 이상 큼. 선명하게 HOSTILE로 읽은 표본이 MIN_HOSTILE장은 있어야 하고, Esc는 마지막 표본이
     선명한 HOSTILE일 때만 보낸다(흐리면 선명해질 때까지 더 본다. 전투가 막 시작되는 전환 프레임에 누르지 않기 위해서다).
     못 읽은 프레임의 '전투 신호 꺼짐'은 같은 띠를 읽은 이력에서 나오므로 독립 근거는 아래 위협 표시 확인이다.
   - 카드 전투 신호가 켜진 표본이 없고,
   - 피격 방향 호, 해골, 마름모, 갈매기표, 조준선 빨강이 없다.
아니면 보내지 않는다(그대로 둔다).

    python -m agent.spikes.esc_once "<게임 창 제목>"
시험: python -m unittest agent.tests.test_esc_once
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

GAME = 'cyberpunk2077'
CYAN_MIN, RED_MAX, AGE_MAX_S = 0.012, 0.02, 1.0
WINDOW_S, SAMPLE_S, MIN_SAMPLES = 3.0, 0.2, 8
# 글자를 못 읽은 HOSTILE 띠의 한계. 카드 perception 전투 절(banner.match_min·hostile_max_frac, 첫 check의 gt)과 같다(시험으로 고정).
DIM_MIN, DIM_MARGIN, BAND_MIN, BAND_MAX = 0.55, 0.10, 0.3, 0.62
MIN_HOSTILE = 3
TEMPLATE_DIR = Path(__file__).resolve().parents[2] / 'games' / GAME / 'templates'
REF_SIZE = (1280, 720)
BANNER_SEARCH = (1090, 164, 1234, 200)                  # 1280x720 기준 x0, y0, x1, y1
# 12-06 실측: 아래 BANNER_MIN·BANNER_MARGIN은 저장 프레임에서 정했다.
BANNER_MIN, BANNER_MARGIN = 0.70, 0.20
# 'hostile' 템플릿 원본에는 미니맵 시야 원뿔이 겹쳐 있어, 원뿔이 다른 글자를 가리면 점수가 BANNER_MIN 밑으로 간다(12-06 0.674).
# 원뿔 없는 템플릿(세션 20261206-055359 frames[40::20] 138장에서 가장 잦은 위치의 화소별 중앙값)과의 점수 중 큰 쪽을 쓴다. COMBAT 띠를 거르려고 띠 색 비율이
# 카드의 hostile_max_frac 이상이면 hostile로 읽지 않는다. 12-05·06 저장 프레임 5,188장의 COMBAT 띠 중 hostile로 읽은 것 0.
EXTRA_HOSTILE = 'minimap_area_hostile_clean.png'
THREAT_FLAGS = ('enemy_seen', 'enemy_chevron', 'enemy_cover')


def minimap_colours(img) -> tuple:
    """RGB 프레임의 미니맵 (빨강 비율, 청록 비율)."""
    h, w = img.shape[:2]
    r = np.ascontiguousarray(img[int(h * 0.035):int(h * 0.265), int(w * 0.848):int(w * 0.968), :3])
    hsv = cv2.cvtColor(r, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = (((H < 10) | (H > 170)) & (S > 120) & (V > 110)).mean()
    cyan = ((H >= 80) & (H <= 100) & (S > 90) & (V > 110)).mean()
    return float(red), float(cyan)


def load_templates(folder: Path = TEMPLATE_DIR) -> dict:
    out = {}
    for kind, name in (('hostile', 'minimap_area_hostile.png'), ('combat', 'minimap_combat.png'),
                       ('hostile_clean', EXTRA_HOSTILE)):
        t = cv2.imdecode(np.fromfile(str(folder / name), np.uint8), cv2.IMREAD_GRAYSCALE)
        if t is None:
            raise FileNotFoundError(folder / name)
        out[kind] = t
    return out


def banner_scores(img, templates: dict) -> dict:
    """RGB 프레임의 미니맵 아래 띠 글자와 각 템플릿의 최대 상관(-1..1)."""
    g = cv2.cvtColor(np.ascontiguousarray(img[:, :, :3]), cv2.COLOR_RGB2GRAY)
    if (g.shape[1], g.shape[0]) != REF_SIZE:
        g = cv2.resize(g, REF_SIZE, interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = BANNER_SEARCH
    crop = g[y0:y1, x0:x1]
    out = {}
    for kind, t in templates.items():
        score = float(cv2.matchTemplate(crop, t, cv2.TM_CCOEFF_NORMED).max())
        out[kind] = score if np.isfinite(score) else 0.0
    if 'hostile_clean' in out:
        out['hostile'] = max(out['hostile'], out.pop('hostile_clean'))
    return out


def banner_kind(scores: dict, frac: float, max_frac: float):
    """'hostile' | 'combat' | None(못 읽음). 띠 색 비율 frac이 max_frac 이상이면 글자가 hostile 같아도 못 읽은 것으로 친다."""
    best, other = ('hostile', 'combat') if scores['hostile'] >= scores['combat'] else ('combat', 'hostile')
    if scores[best] >= BANNER_MIN and scores[best] - scores[other] >= BANNER_MARGIN:
        return None if best == 'hostile' and frac >= max_frac else best
    return None


def threat(sample: dict):
    """표본에 있는 위협 표시 이름. 없으면 None."""
    signals = sample['signals']
    if signals.get('hit_direction_deg') is not None:
        return 'hit_direction'
    for name in THREAT_FLAGS:
        if signals.get(name):
            return name
    if signals.get('reticle_state') == 'red':
        return 'reticle_red'
    return None


def plain_gameplay(sample: dict) -> bool:
    return sample['cyan'] >= CYAN_MIN and sample['red'] < RED_MAX


def hostile_banner(sample: dict):
    """'clear'(띠를 HOSTILE로 읽음) | 'dim'(못 읽었지만 흐려진 HOSTILE 띠로 볼 수 있음) | None(보내면 안 됨)."""
    signals = sample['signals']
    if sample['banner'] == 'hostile':
        return None if signals.get('combat') else 'clear'
    if sample['banner'] is not None or signals.get('combat') is not False:
        return None
    scores, frac = sample.get('scores'), signals.get('combat_frac')
    if scores is None or frac is None or not BAND_MIN < frac < BAND_MAX:
        return None
    return 'dim' if scores['hostile'] >= DIM_MIN and scores['hostile'] - scores['combat'] >= DIM_MARGIN else None


def hostile_exception(samples: list) -> tuple:
    """(허용, 이유). samples는 시간 순 {t, state_class, banner, signals, red, cyan}."""
    if len(samples) < MIN_SAMPLES or samples[-1]['t'] - samples[0]['t'] < WINDOW_S:
        return False, f'표본 부족({len(samples)}개)'
    clear = 0
    for s in samples:
        if s['state_class'] != 'gameplay':
            return False, f"gameplay 아님({s['state_class']})"
        kind = hostile_banner(s)
        if kind is None:
            return False, f"띠가 HOSTILE 아님 또는 전투 신호({s['banner']})"
        found = threat(s)
        if found:
            return False, f'위협 표시({found})'
        clear += kind == 'clear'
    if hostile_banner(samples[-1]) != 'clear':
        return False, '마지막 표본이 선명한 HOSTILE 아님'
    if clear < MIN_HOSTILE:
        return False, f'선명한 HOSTILE 읽기 부족({clear}개)'
    return True, 'HOSTILE 구역 예외'


class Reader:
    """카드의 분류기·지각 신호로 RGB 프레임 한 장을 표본 dict로 만든다."""

    def __init__(self):
        from agent.perception import combat_hud, enemy_marker, hit_direction
        from agent.spikes import l3_labels as L
        from agent.world.gamecard import GameCard
        self._L = L
        paths = L.paths(GAME)
        self._data = L.load_card_data(GAME)

        class Args:
            knn = None

        self._clf = L.make_classifier(self._data, paths['card_dir'], L.resolve_knn(Args, paths, self._data))
        card = GameCard.from_dict(self._data, paths['card_dir'])
        self._extra = L.route_signals(self._data, paths['card_dir'])
        self._signals = (combat_hud.make_signals(card.combat_hud(), base_dir=card.base_dir),   # 이력이 있다
                         enemy_marker.make_signals(card.enemy_marker()),
                         hit_direction.make_signals(card.hit_direction()))
        self._templates = load_templates()
        spec = card.combat_hud()
        check = spec['checks'][0]
        max_frac = float(spec['banner']['hostile_max_frac'])
        self._banner_frac = lambda rgb: combat_hud.combat_ratio(rgb, check['rect'], check['ranges'])
        self._max_frac = max_frac

    def read(self, rgb, t: float) -> dict:
        state, _ = self._clf.predict(rgb, self._L.frame_signals(rgb, self._extra))
        signals = {}
        for fn in self._signals:
            signals.update(fn(rgb))
        red, cyan = minimap_colours(rgb)
        scores = banner_scores(rgb, self._templates)
        frac = self._banner_frac(rgb)
        return {'t': t, 'state': state, 'state_class': self._data['states'].get(state, {}).get('class'),
                'banner': banner_kind(scores, frac, self._max_frac), 'scores': scores, 'banner_frac': frac,
                'signals': signals, 'red': red, 'cyan': cyan}


def run(grab, reader, backend, hwnd, clock=time.monotonic, sleep=time.sleep, out=print) -> bool:
    """grab() -> RGB 프레임 또는 None. 조건이 맞으면 Esc를 한 번 보내고 True."""
    def shot():
        for _ in range(20):
            img = grab()
            if img is not None:
                return img, clock()
            sleep(0.05)
        return None, 0.0

    img, t = shot()
    if img is None:
        out('캡처 실패 - 누르지 않음')
        return False
    sample = reader.read(img, t)
    out(f"minimap red {sample['red']:.3f} cyan {sample['cyan']:.3f} 띠 {sample['banner']}")
    if not plain_gameplay(sample):
        if hostile_banner(sample) is None:
            out('gameplay 아님 또는 COMBAT - 누르지 않음')
            return False
        samples = [sample]
        while (samples[-1]['t'] - samples[0]['t'] < WINDOW_S or len(samples) < MIN_SAMPLES
               or (hostile_banner(samples[-1]) == 'dim' and len(samples) <= 100)):
            sleep(SAMPLE_S)
            img, t = shot()
            if img is None:
                out('캡처 실패 - 누르지 않음')
                return False
            samples.append(reader.read(img, t))
            last = samples[-1]
            if len(samples) > 100 or hostile_banner(last) is None or last['state_class'] != 'gameplay' or threat(last):
                break
        ok, why = hostile_exception(samples)
        out(f'{why}: 표본 {len(samples)}개, {samples[-1]["t"] - samples[0]["t"]:.1f}초')
        if not ok:
            out('누르지 않음')
            return False
        sample = samples[-1]
    if backend.foreground_hwnd() != hwnd or clock() - sample['t'] > AGE_MAX_S:
        out('전경 아님 또는 프레임 1초 넘음 - 누르지 않음')
        return False
    backend.key(0x01, True, False)
    sleep(0.08)
    backend.key(0x01, False, False)
    out(f"esc sent {hwnd} frame age {clock() - sample['t']:.2f}s")
    return True


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    from agent.harness import capture as cap
    from agent.harness.winapi import RealWinBackend, find_window_by_title
    title = argv[0]
    hwnd = find_window_by_title(title)
    if not hwnd:
        print('창 없음')
        return 1
    backend = RealWinBackend()
    if backend.foreground_hwnd() != hwnd and not backend.set_foreground(hwnd):
        print('전경으로 못 가져옴 - 누르지 않음')
        return 1
    time.sleep(0.3)
    if backend.foreground_hwnd() != hwnd:
        print('전경 아님 - 누르지 않음')
        return 1
    reader = Reader()
    cap.enable_dpi_awareness()
    grabber = cap.make_backend('wgc', hwnd=cap.find_window(title))

    def grab():
        img = grabber.grab()
        return None if img is None else np.ascontiguousarray(img[:, :, :3])

    return 0 if run(grab, reader, backend, hwnd) else 1


if __name__ == '__main__':
    sys.exit(main())
