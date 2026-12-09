"""블랙보드 관측 신호(Observation.signals)의 표준 이름 표와 옛 이름 별칭.

지각 모듈은 지금도 옛 이름(enemy_*, marker_*)을 낸다. 새 코드(탐지기, 위협 대응 제어기)는 표준 이름을 쓰고
read(signals, 표준 이름)으로 읽는다. 표준 키를 먼저 보고 없으면 옛 키를 본다. 옛 이름으로 읽으면 옛 키만 본다
(enemy_seen을 달라고 했는데 범용 탐지기의 target_seen이 나오지 않게).
반대 방향(표준 이름만 낸 새 탐지기의 값을 옛 키에 채우기)은 하지 않는다. 옛 BT 전투 가지는 enemy_seen을 게임이 띄운 적대
표시로 믿고 쏘므로, 범용 탐지기의 대상(target_*)이 enemy_*로 새면 적대가 아닌 사람을 쏠 수 있다.
관측 신호와 기록은 이 모듈이 바꾸지 않는다.
"""
from __future__ import annotations

from typing import Any, Mapping, NamedTuple, Optional


class Signal(NamedTuple):
    concept: str            # 카드 perception.<개념>의 개념 이름(frame은 코어가 늘 내는 화면 신호)
    legacy: Optional[str]   # 옛 이름. None이면 표준 이름이 지금 쓰는 이름이다
    meaning: str


def _s(concept: str, meaning: str, legacy: Optional[str] = None) -> Signal:
    return Signal(concept, legacy, meaning)


SIGNALS: dict[str, Signal] = {
    # 코어 화면 신호
    'motion': _s('frame', '앞 프레임과의 평균 변화 0..1'),
    'self_motion': _s('frame', '가림 영역을 뺀 화면 변화'),
    'dark': _s('frame', '어두움 0..1'),
    'letterbox': _s('frame', '위아래 검은 띠'),
    'place': _s('frame', '장소 지문(16진)'),
    'flow_x': _s('frame', '화면 흐름 x -1..1'),
    'flow_y': _s('frame', '화면 흐름 y -1..1'),
    # enemy: 조준 대상. 발사해도 되는지는 이 표가 아니라 행동 코드의 안전 규칙(contracts.py)이 정한다
    'target_seen': _s('enemy', '조준 대상이 보인다', 'enemy_seen'),
    'targets': _s('enemy', '대상 탐지기의 대상 목록(dict: t_ns, frame_id, hfov_deg, items[]). 조준 전용'),
    'detector_error': _s('enemy', '대상 탐지기를 쓸 수 없는 까닭(str)'),
    'target_count': _s('enemy', '보이는 대상 수', 'enemy_count'),
    'target_x': _s('enemy', '대상 중심 x 0..1', 'enemy_x'),
    'target_y': _s('enemy', '대상 중심 y 0..1', 'enemy_y'),
    'target_yaw': _s('enemy', '대상 좌우 각(도, 오른쪽 +)', 'enemy_yaw'),
    'target_pitch': _s('enemy', '대상 위아래 각(도, 아래 +)', 'enemy_pitch'),
    'target_occluded': _s('enemy', '가려진 대상 표시(발사 근거 아님, 돌기에만)', 'enemy_cover'),
    'target_occluded_yaw': _s('enemy', '가려진 대상 좌우 각', 'enemy_cover_yaw'),
    'target_occluded_pitch': _s('enemy', '가려진 대상 위아래 각(조준 전용)', 'enemy_cover_pitch'),
    'target_occluded_x': _s('enemy', '가려진 대상 중심 x 0..1, 없으면 -1', 'enemy_cover_x'),
    'target_occluded_y': _s('enemy', '가려진 대상 중심 y 0..1, 없으면 -1', 'enemy_cover_y'),
    'target_hpbar': _s('enemy', '적/포탑 가로 체력 막대(발사 근거 아님, 조준 전용)', 'enemy_hpbar'),
    'target_hpbar_yaw': _s('enemy', '적/포탑 가로 체력 막대 좌우 각', 'enemy_hpbar_yaw'),
    'target_hpbar_pitch': _s('enemy', '적/포탑 가로 체력 막대 위아래 각', 'enemy_hpbar_pitch'),
    'target_weak': _s('enemy', '몸 표시 없이 고립된 갈매기표만 있는 대상(약한 근거, engage_chevron 전용)', 'enemy_chevron'),
    'target_weak_x': _s('enemy', '약한 대상 중심 x 0..1, 없으면 -1', 'enemy_chevron_x'),
    'target_weak_y': _s('enemy', '약한 대상 중심 y 0..1, 없으면 -1', 'enemy_chevron_y'),
    'target_weak_w': _s('enemy', '약한 대상 표시 너비 px', 'enemy_chevron_w'),
    'target_weak_h': _s('enemy', '약한 대상 표시 높이 px', 'enemy_chevron_h'),
    'target_weak_ring': _s('enemy', '약한 대상 둘레 색 비율', 'enemy_chevron_ring'),
    'target_weak_yaw': _s('enemy', '약한 대상 좌우 각', 'enemy_chevron_yaw'),
    'target_weak_pitch': _s('enemy', '약한 대상 위아래 각', 'enemy_chevron_pitch'),
    'target_weak_alts': _s('enemy', '주 갈매기표와 가로 10도 이상 떨어진 보조 고립 갈매기표 (yaw, pitch) 목록(최대 4개)', 'enemy_chevron_alts'),
    # hostile_signal: 게임이 적대라고 알려 주는 표시
    'reticle_state': _s('hostile_signal', '조준선 상태 red|cyan|unknown. 지금 BT는 청록 관문(쏘지 않음)에만 쓰고 발사 근거로 쓰지 않는다'),
    'hit_confirm': _s('hostile_signal', '맞힘 표시'),
    'combat': _s('hostile_signal', '전투 신호(이력 처리됨)'),
    'combat_frac': _s('hostile_signal', '전투 신호 첫 검사의 색 비율'),
    'area_hostile': _s('hostile_signal', '적대 구역 띠 True|False|None'),
    'hit_direction_deg': _s('hostile_signal', '피격 방향(정면 0, 시계 방향 +), 없으면 None'),
    'threat_alert_bearing_deg': _s('hostile_signal', '미니맵 경계 표시 방위'),
    'threat_alert_dist': _s('hostile_signal', '미니맵 경계 표시 거리'),
    'hostile_alerts': _s('hostile_signal', '미니맵 경계 표시 전체 (방위 도, 거리 px) 목록(최대 8개)', 'threat_alerts'),
    'threat_icon_bearing_deg': _s('hostile_signal', '미니맵 위협 아이콘 방위'),
    'threat_icon_dist': _s('hostile_signal', '미니맵 위협 아이콘 거리'),
    # objective: 목표 표시와 경로
    'objective_seen': _s('objective', '목표 표시가 보인다', 'marker_seen'),
    'objective_bearing': _s('objective', '목표 표시 방위', 'marker_bearing'),
    'objective_edge': _s('objective', '목표 표시가 화면 가장자리', 'marker_edge'),
    'objective_x': _s('objective', '목표 표시 x', 'marker_x'),
    'objective_y': _s('objective', '목표 표시 y', 'marker_y'),
    'objective_close': _s('objective', '가까울 때만 뜨는 목표 아이콘이 보인다'),
    'route_visible': _s('route', '경로선이 보인다'),
    'route_bearing': _s('route', '경로 방위'),
    'route_branches': _s('route', '경로 갈래'),
    'route_arrow': _s('route', '자기 화살표'),
    'route_thumb': _s('route', '미니맵 썸네일'),
    'route_reach_px': _s('route', '화살표에서 주 경로 최원점까지 직선 거리(ROI 픽셀)'),
    'route_remaining': _s('route', '남은 경로(읽기만 약속, 지금 생산자 없음)'),
    # hp, ammo, weapon
    'hp': _s('hp', '체력 숫자(확정값), 모르면 None'),
    'hp_frac': _s('hp', '체력 비율'),
    'hp_read': _s('hp', '이번 프레임의 읽기'),
    'hp_bar': _s('hp', '체력 막대가 보인다(피해 중)'),
    'hp_bar_frac': _s('hp', '체력 막대 색 비율'),
    'burn_cue': _s('hp', '지속 피해 상태 아이콘'),
    'burn_cue_deny': _s('hp', '위 신호의 거부 색'),
    'burn_cue_score': _s('hp', '위 신호의 일치 점수'),
    'burn_cue_x': _s('hp', '위 신호의 일치 x'),
    'ammo_mag': _s('ammo', '탄창(못 읽으면 None)'),
    'ammo_reserve': _s('ammo', '예비 탄약'),
    'ammo_empty': _s('ammo', '탄창과 예비가 모두 0'),
    'ammo_low': _s('ammo', '탄약 부족'),
    'ammo_mag_left': _s('ammo', '두 자루 꼴의 왼쪽 탄창'),
    'ammo_mag_right': _s('ammo', '두 자루 꼴의 오른쪽 탄창'),
    'weapon_name': _s('weapon', '든 무기 이름'),
    'weapon_class': _s('weapon', '든 무기 종류'),
    'weapon_slot': _s('weapon', '든 무기 슬롯(지금 HUD에는 번호가 없어 늘 None)'),
    'weapon_drawn': _s('weapon', '무기를 들었다'),
    'gadget_ready': _s('weapon', '가젯을 쓸 수 있다'),
    # 몸과 상호작용
    'stance': _s('body', '자세 stand|crouch|None'),
    'stance_read': _s('body', '이번 프레임의 자세 읽기'),
    'in_vehicle': _s('body', '탈것 안'),
    'prompt_cue': _s('interact', '상호작용 안내 키 상자'),
    'prompt_cue_deny': _s('interact', '안내의 거부 색'),
    'prompt_cue_score': _s('interact', '안내 일치 점수'),
    'prompt_cue_x': _s('interact', '안내 일치 x'),
    'prompt_on': _s('interact', '안내가 켜짐'),
    'talk_cue': _s('talk', '대화 진행 안내'),
    'talk_cue_deny': _s('talk', '대화 안내의 거부 색'),
    'talk_cue_score': _s('talk', '대화 안내 일치 점수'),
    'talk_cue_x': _s('talk', '대화 안내 일치 x'),
    'talk_sub': _s('talk', '대사 자막'),
    'talk_sub_frac': _s('talk', '자막 색 비율'),
    # 화면 탐색(freespace)
    'door_seen': _s('space', '문틈이 보인다'),
    'door_bearing': _s('space', '문틈 방위'),
    'door_width': _s('space', '문틈 너비'),
    'near_wall': _s('space', '벽이 가깝다'),
    'landmarks': _s('space', '화면에 보이는 표지 목록'),
}

LEGACY: dict[str, str] = {s.legacy: name for name, s in SIGNALS.items() if s.legacy is not None}
"""옛 이름 -> 표준 이름."""


def canonical(name: str) -> str:
    """옛 이름이면 표준 이름, 아니면 그대로."""
    return LEGACY.get(name, name)


def legacy_name(name: str) -> str:
    """표준 이름의 옛 이름. 옛 이름이 없으면 그대로."""
    sig = SIGNALS.get(name)
    return sig.legacy if sig is not None and sig.legacy is not None else name


def read(signals: Mapping[str, Any], name: str, default: Any = None) -> Any:
    """이름 그대로의 키를 읽고, 표준 이름인데 그 키가 없으면 옛 키를 읽는다. 옛 이름은 표준 키로 넘어가지 않는다.
    None 값도 그 키의 값이다."""
    if name in signals:
        return signals[name]
    old = legacy_name(name)
    if old in signals:
        return signals[old]
    return default
