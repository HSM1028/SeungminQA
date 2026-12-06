"""장소 키 반증 시험 도구(실험 ①, 게임 없음): 서술자 벡터 열에 온라인 군집으로 장소 id를 붙이고, 사람이 붙인 라벨로 채점한다.

벡터는 L2 정규화한다고 본다(코사인 유사도 = 내적). 군집은 시간순 온라인이다. 가장 비슷한 중심의 유사도가 tau 이상이면 그 id, 아니면 새 id.
중심은 정규화한 평균이라 들어온 벡터로 천천히 움직인다. 이는 PlaceKeyer 구현(world/place_memory.py)과 같은 규칙이다.
순수 계산이다(numpy만). 프레임 읽기·인코더는 호출하는 쪽이 한다.

채점(라벨 = (인덱스, 라벨 문자열) 목록, 인덱스는 벡터 열의 위치, times는 인덱스별 초):
- revisit_rate: 같은 라벨이고 시간 간격 >= min_gap_s인 쌍 가운데 같은 id를 받은 비율.
- merge_rate: 라벨이 다른 쌍 가운데 같은 id를 받은 비율. exclude_pairs에 든 라벨 쌍(순서 무관)은 뺀 값도 낸다.
"""
from __future__ import annotations

import itertools
from typing import Iterable, Optional, Sequence

import numpy as np


def cluster_online(vecs: np.ndarray, tau: float) -> list[int]:
    """시간순으로 id를 붙인다. vecs: (N, D) 노름 1."""
    vecs = np.asarray(vecs, dtype=np.float64)
    if vecs.ndim != 2:
        raise ValueError('vecs는 (N, D)여야 한다')
    cents: list[np.ndarray] = []
    sums: list[np.ndarray] = []
    ids: list[int] = []
    for v in vecs:
        if cents:
            sims = np.asarray(cents) @ v
            j = int(np.argmax(sims))
        if cents and sims[j] >= tau:
            sums[j] = sums[j] + v
            c = sums[j] / max(np.linalg.norm(sums[j]), 1e-12)
            cents[j] = c
            ids.append(j)
        else:
            cents.append(v / max(np.linalg.norm(v), 1e-12))
            sums.append(v.copy())
            ids.append(len(cents) - 1)
    return ids


def score(ids: Sequence[int], times: Sequence[float], labels: Iterable[tuple[int, str]], min_gap_s: float = 60.0,
          exclude_pairs: Iterable[tuple[str, str]] = ()) -> dict:
    """위 docstring의 채점. 쌍이 없으면 해당 비율은 None."""
    ex = {frozenset(p) for p in exclude_pairs}
    lab = list(labels)
    rv_n = rv_ok = mg_n = mg_ok = mx_n = mx_ok = 0
    for (i, a), (j, b) in itertools.combinations(lab, 2):
        same = ids[i] == ids[j]
        if a == b:
            if abs(times[i] - times[j]) >= min_gap_s:
                rv_n += 1
                rv_ok += same
        else:
            mg_n += 1
            mg_ok += same
            if frozenset((a, b)) not in ex:
                mx_n += 1
                mx_ok += same
    r = lambda ok, n: (ok / n) if n else None
    return {'revisit_rate': r(rv_ok, rv_n), 'revisit_pairs': rv_n,
            'merge_rate': r(mg_ok, mg_n), 'merge_pairs': mg_n,
            'merge_rate_excl': r(mx_ok, mx_n), 'merge_pairs_excl': mx_n,
            'places': len(set(ids))}


def pick_tau(taus: Sequence[float], results: Sequence[dict], revisit_min: float = 0.8, merge_max: float = 0.1) -> Optional[float]:
    """문턱 고르기(측정 전에 고정한 규칙): 두 기준을 다 만족하는 tau 중 merge_rate가 가장 작은 것(같으면 큰 tau).
    없으면 revisit_rate - merge_rate가 가장 큰 tau. 비율이 None인 결과는 건너뛴다. 모두 건너뛰면 None."""
    ok = [(r['merge_rate'], -t) for t, r in zip(taus, results)
          if r['revisit_rate'] is not None and r['merge_rate'] is not None
          and r['revisit_rate'] >= revisit_min and r['merge_rate'] <= merge_max]
    if ok:
        return -min(ok)[1]
    cand = [(r['revisit_rate'] - r['merge_rate'], t) for t, r in zip(taus, results)
            if r['revisit_rate'] is not None and r['merge_rate'] is not None]
    return max(cand)[1] if cand else None
