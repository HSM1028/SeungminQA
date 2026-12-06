"""상황 서명: HUD 신호만으로 이산 문자열 키를 만드는 순수 함수(nav-core 설계 3절·7절).

겉모습 장소 키(place_memory의 CosineKeyer)와 달리 화면 특징을 쓰지 않고, 이미 지각이 내는 HUD 신호와
Navigator가 넘기는 직전 선택 기록만 읽는다. 파일·시계·모델 호출이 없고 표준 라이브러리만 쓴다(같은 입력은 같은 키).
미션별 지식(좌표·장소 이름)은 넣지 않는다.

읽는 snap 경로(runtime/agent.py:367 `snap = self.bb.snapshot()` = 블랙보드 dict 사본, contracts.py:837 resolve와 같은 점 경로 규칙):
  obs.signals.route_visible / objective_floor / marker_seen / marker_edge / marker_y
      snap['obs']는 Observation 객체(.signals 매핑)이거나 시험용 dict다. 매핑이면 키로, 아니면 속성으로 읽는다(resolve와 같다).
  objective_dist.stable_m / stable_t_ns
      bb 키가 snap 최상위에 그대로 들어 있다(snap['objective_dist'], 쓰는 곳 perception/marker_dist.py:309, 읽는 곳
      runtime/mission_breakaway.py:284). 'bb' 하위 키는 없다.
  stuck, blocked
      같은 방식으로 snap['stuck'], snap['blocked'](runtime/agent.py:415-416).
  nav.last_goal_delta / nav.last / nav.last_ok
      Navigator가 약속 시작 때 snap['nav'] dict로 공급한다(이 파일은 읽기만).

키 형식: 고른 필드를 순서대로 '|'로 이은 문자열. 예 r1|vhi|dna|s0(기본 필드 r v d s). 필드가 비면 전역 상수 'g'.
  기본에서 t(추세)·p(직전 선택)를 뺐다: 두 필드는 직전 약속의 결과로 정해져 실패 직후 키가 바뀌므로, 키가 같을 때만 걸리는
  금기·같은 실패 반복 지표가 꺼진다. 카드 mission.nav.key.fields로 켤 수는 있다(예 ["r","v","d","t","s","p"]).
  r 경로선        r1(보임) r0(안 보임) rna(신호 없음)
  v 높이          vup vdown vsame(objective_floor) | vnone(마커 없음) voff(화면 가장자리) vhi vmid vlo(marker_y)
  d 거리 구간     dna(없음·낡음) d0..dN(dist_bins_m 경계로 나눈 구간. 기본 d0 <25, d1 <100, d2 <300, d3 이상)
  t 추세          t-(직전 약속에서 목표에 가까워짐) t+(멀어짐) t0(변화 없음·모름)
  s 끼임          sS(stuck) sB(blocked) s0
  p 직전 선택     p<이름>+(성공) p<이름>-(실패) p<이름>?(모름) pnone(직전 선택 없음)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional

_ALL_FIELDS = ('r', 'v', 'd', 't', 's', 'p')
_DEFAULT_FIELDS = ('r', 'v', 'd', 's')
_SPEC_KEYS = ('top_y', 'low_y', 'dist_bins_m', 'stale_ms', 'fields')


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


@dataclass(frozen=True)
class KeyParams:
    top_y: float = 0.15                 # marker_y가 이보다 작으면 vhi
    low_y: float = 0.65                 # marker_y가 이보다 크면 vlo
    dist_bins_m: tuple = (25, 100, 300)  # 거리 구간 경계(오름차순)
    stale_ms: float = 5000              # 확정 거리가 이보다 낡으면 dna
    fields: tuple = _DEFAULT_FIELDS     # 키에 넣을 필드와 순서(t·p는 기본에서 뺐다: 모듈 설명 참고)

    @classmethod
    def from_spec(cls, spec: Optional[Mapping]) -> 'KeyParams':
        """카드 mission.nav.key 절에서 만든다. None이면 기본값, 없는 키는 기본값. 틀리면 ValueError."""
        if spec is None:
            return cls()
        if not isinstance(spec, Mapping):
            raise ValueError('mission.nav.key: 절이 매핑이 아니다')
        unknown = sorted(str(k) for k in spec if k not in _SPEC_KEYS)
        if unknown:
            raise ValueError('mission.nav.key: 알 수 없는 키 %s' % unknown)
        base = cls()
        top_y = spec.get('top_y', base.top_y)
        low_y = spec.get('low_y', base.low_y)
        for name, v in (('top_y', top_y), ('low_y', low_y)):
            if not _is_number(v) or not 0 <= v <= 1:
                raise ValueError('mission.nav.key.%s: 0..1의 수여야 한다' % name)
        if not top_y < low_y:
            raise ValueError('mission.nav.key: top_y는 low_y보다 작아야 한다')
        bins = spec.get('dist_bins_m', base.dist_bins_m)
        if not isinstance(bins, (list, tuple)) or not bins or not all(_is_number(b) and b > 0 for b in bins):
            raise ValueError('mission.nav.key.dist_bins_m: 양수의 비지 않은 목록이어야 한다')
        if any(a >= b for a, b in zip(bins, bins[1:])):
            raise ValueError('mission.nav.key.dist_bins_m: 오름차순이어야 한다')
        stale_ms = spec.get('stale_ms', base.stale_ms)
        if not _is_number(stale_ms) or stale_ms <= 0:
            raise ValueError('mission.nav.key.stale_ms: 양수여야 한다')
        fields = spec.get('fields', base.fields)
        if (not isinstance(fields, (list, tuple)) or any(f not in _ALL_FIELDS for f in fields)
                or len(set(fields)) != len(fields)):
            raise ValueError('mission.nav.key.fields: %s 중 겹치지 않는 값의 목록이어야 한다' % (_ALL_FIELDS,))
        return cls(top_y=float(top_y), low_y=float(low_y), dist_bins_m=tuple(bins), stale_ms=stale_ms,
                   fields=tuple(fields))


def _get(cur: Any, key: str) -> Any:
    """매핑이면 키로, 아니면 속성으로 한 단계 읽는다(contracts.resolve와 같은 규칙). 없으면 None."""
    if isinstance(cur, Mapping):
        return cur.get(key)
    return getattr(cur, key, None)


def _signal(snap: Mapping, name: str) -> Any:
    return _get(_get(snap.get('obs'), 'signals'), name)


def _field_r(snap: Mapping, now_ns: int, p: KeyParams) -> str:
    v = _signal(snap, 'route_visible')
    return 'r1' if v is True else 'r0' if v is False else 'rna'


def _field_v(snap: Mapping, now_ns: int, p: KeyParams) -> str:
    floor = _signal(snap, 'objective_floor')
    if floor in ('up', 'down', 'same'):
        return 'v' + floor
    if _signal(snap, 'marker_seen') is not True:
        return 'vnone'
    edge = _signal(snap, 'marker_edge')
    if isinstance(edge, str) and edge != 'none':
        return 'voff'
    y = _signal(snap, 'marker_y')
    if not _is_number(y):
        return 'vnone'
    return 'vhi' if y < p.top_y else 'vlo' if y > p.low_y else 'vmid'


def _field_d(snap: Mapping, now_ns: int, p: KeyParams) -> str:
    dist = snap.get('objective_dist')
    if not isinstance(dist, Mapping):
        return 'dna'
    m, t_ns = dist.get('stable_m'), dist.get('stable_t_ns')
    if not _is_number(m) or not _is_int(t_ns) or (now_ns - t_ns) / 1e6 > p.stale_ms:
        return 'dna'
    return 'd%d' % sum(1 for b in p.dist_bins_m if m >= b)


def _nav(snap: Mapping) -> Mapping:
    nav = snap.get('nav')
    return nav if isinstance(nav, Mapping) else {}


def _field_t(snap: Mapping, now_ns: int, p: KeyParams) -> str:
    delta = _nav(snap).get('last_goal_delta')
    if not _is_number(delta):
        return 't0'
    return 't-' if delta < 0 else 't+' if delta > 0 else 't0'


def _field_s(snap: Mapping, now_ns: int, p: KeyParams) -> str:
    return 'sS' if snap.get('stuck') else 'sB' if snap.get('blocked') else 's0'


def _field_p(snap: Mapping, now_ns: int, p: KeyParams) -> str:
    nav = _nav(snap)
    last = nav.get('last')
    if not isinstance(last, str) or not last:
        return 'pnone'
    ok = nav.get('last_ok')
    return 'p' + last + ('+' if ok is True else '-' if ok is False else '?')


_FIELD_FUNCS = {'r': _field_r, 'v': _field_v, 'd': _field_d, 't': _field_t, 's': _field_s, 'p': _field_p}


def situation_key(snap: Mapping, now_ns: int, params: KeyParams = KeyParams()) -> str:
    """snap에서 상황 서명 문자열을 만든다. 신호가 없으면 na·none 값이 되고 예외를 내지 않는다. fields가 비면 'g'(전역)."""
    if not params.fields:
        return 'g'
    return '|'.join(_FIELD_FUNCS[f](snap, now_ns, params) for f in params.fields)
