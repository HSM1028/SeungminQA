"""위협 대응 제어기 재생 지표(설계 control_design_1206.md §5.1). 기본은 타임라인만으로 옛 에이전트의 기록 기준선을 내고(W3a),
--controller는 저장 프레임을 제어기에 다시 먹여 기준선과 나란히 낸다(W3b).

prototype-local-qa/qa 에서:

  ..\\.venv\\Scripts\\python -m agent.spikes.threat_replay <세션 폴더>... [--out 결과.json] [--md 표.md] [--align-deg 5]
  ..\\.venv\\Scripts\\python -m agent.spikes.threat_replay --controller [--targets 폴더] [--card gamecard.json]
        [--lag-ms 40] <세션 폴더>... [--out 결과.json] [--md 표.md]

기본 모드는 세션 폴더의 timeline.jsonl만 읽는다. 표(markdown)는 표준 출력에도 낸다. 사람 입력 구간(RUNS)은 첫 사건 기준 초로 빼고,
macro 의도는 세지 않는다. M1·M2·M3의 정의는 artifacts/scratch-20261205/input_conflicts.py와 같다.

  M1  좌우 반전: |dx| >= 95인 move만 차례로 놓고 이웃한 둘이 1초 안에 부호가 반대인 쌍
  M2  hold의 w<->s, a<->d: 1초 안에 앞선 반대 키가 있는 hold(hold 하나에 많아야 한 번)
  M3  c 두 번: 이웃한 c 의도 둘이 2초 안
  M4  1초 창(int(초))에서 의도를 낸 주인 수. tag 종류와, input_conflicts.py의 가지(look을 사건으로 나눔) 두 가지로 센다
  M5  engage 지속 합 / 전투 시간, engage_end의 lost와 halted/lost 수
  M7  전투 창마다 첫 적대 근거(관측 표본의 빨강 2연속 또는 정렬된 해골)에서 첫 fire 의도까지. 기록 관측은 약 2 Hz 표본이라
      지연이 음수일 수 있다(BT는 본 근거를 표본이 놓침). 갈매기표의 발사 문은 타임라인으로 다시 볼 수 없어, 문을 거치지 않은
      정렬된 갈매기표를 넣은 값은 따로 낸다.

전투 창은 combat_start..combat_end다(끝이 없으면 마지막 사건까지). 지표 함수는 (시각 초, 의도 dict) 목록을 받으므로
기록 의도와 제어기 출력 의도에 함께 쓴다.

--controller(전투 창 ±2초만, 구간마다 새 상태):
  틱        기록 tick_stats 시각
  관측      틱 - lag_ms 이하의 가장 최근 저장 프레임. 구간의 저장 프레임을 차례로 모두 카드 신호 함수에 넣는다(enemy_marker,
            combat_hud, hit_direction, hp_number, ammo, prompts). 상태 분류기는 돌리지 않고 관측 상태는 기록 믿음이다
  bb        기록 belief_change, 기록 view(옆 트임), 실제 MissionMonitor.update. bb.blocked는 늘 False
  몸 yaw    기록 input_sent 이동 합과 그 시각(프레임에 반영된 회전). 제어기 출력은 싱크에만 적는다
  탐지기    --targets 폴더의 replay_<세션>.json(agent.spikes.detector_replay 출력). 없으면 HUD만
  트리      카드의 진짜 가지 mission_fire_hold, mission_threat(QA_THREAT=1). 기록 breakaway 구간에는 앞 가지가 선점한다
  M4        제어기만, 그리고 제어기 + 남는 곁가지의 기록 의도(SIDE_TAGS)
  M5        트랙 보유 틱 비율, ctrl_track의 drop·switch·reacquire, 끊긴 뒤 3초 안 ±8도의 새 트랙
  M6        발사 명령 순간의 입력을 설계 §3.7로 다시 본 위반(0이어야 한다)
  M7        기록 fire 의도와 제어기 fire 의도를 같은 재계산 관측 열(약 10 Hz)의 첫 적대 근거에서 잰다
  M8        관측 한 장에 시점 명령 2개 이상, 좌우 키 동시 누름, 발사 키 누름 280 ms 초과
  V1        기록 관측(2 Hz)과 재계산 신호의 일치율(같은 frame_id, 없으면 50 ms 안 가장 가까운 처리 프레임)
  V2        해골이 보인 관측 가운데 탐지 박스에 붙은 비율
열린 고리다: 화면은 제어기의 회전·이동에 반응하지 않는다. 수렴·명중·생존·옆걸음 효과는 잴 수 없다.

AP 측정 창 안에서는 돌리지 않는다(12-11까지).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Callable, Iterable, NamedTuple, Optional

from agent.bt import BehaviorTree, TickContext, default_registry, load_tree
from agent.contracts import MAX_MOVE, Belief, Blackboard, Intent, Observation, Status, null_emit
from agent.control import threat
from agent.harness.recorder import _parse, list_frames
from agent.runtime.mission_combat import (_ammo_empty, _ammo_reloading, _can_fire, _config, _cyan_blocked, _cyan_locked,
                                          _frame_fresh, _hp_dead, _red_unlocks, _signals, register_combat_leaves)
from agent.runtime.mission_firehold import MAX_FIRE_HOLD_MS
from agent.runtime.mission_gate import fire_block
from agent.runtime.mission_monitor import MissionMonitor
from agent.runtime.mission_trees import mission_library
from agent.runtime.monitors import TrackingActuator
from agent.runtime.threat_leaves import (ENV_ENABLE, _attach, _detections, _shift_box, register_threat_leaves,
                                         threat_clause)
from agent.runtime.trees import act, cond, guard, timeout
from agent.world.gamecard import GameCard

# ---------------------------------------------------------------- 상수(input_conflicts.py와 같은 값)

YAW_MIN = 95                     # 마우스 단위. 이보다 작은 가로 이동은 조준 보정으로 본다
REVERSE_S = 1.0
CROUCH_S = 2.0
OPP = {'w': 's', 's': 'w', 'a': 'd', 'd': 'a'}
NAMES = {'fire': 'engage', 'forward': 'route', 'detour': 'detour', 'combat_crouch': 'crouch', 'crouch': 'stealth',
         'combat_skill': 'skill', 'draw': 'draw', 'left': 'left', 'right': 'right', 'back': 'back'}
ACT_KINDS = ('tap', 'hold', 'move')

# M7
ALIGN_DEG = 5.0                  # 카드 mission.combat.align_deg
RED_STREAK = 2
EVIDENCE_GAP_S = 1.0             # 이보다 벌어진 표본은 빨강 연속으로 잇지 않는다
EVIDENCE = ('red', 'skull')
EVIDENCE_CHEVRON = ('red', 'skull', 'chevron_raw')

# 세션 -> (이름, 사람 입력이라 빼는 구간[첫 사건 기준 초, 양끝 포함])
RUNS = {'20261206-022317': ('72차', ()),
        '20261206-023956': ('73차', ((187.4, 197.5),)),
        '20261206-025539': ('74차', ((85.0, 1e9),))}

# --controller
CARD_PATH = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'
LAG_MS = 40.0                    # 지각 지연: 틱보다 이만큼 앞선 프레임까지만 본다
PAD_S = 2.0                      # 전투 창 앞뒤로 더 처리하는 초
BUSY_MS = 60_000
SIDE_TAGS = ('draw', 'heal', 'weapon', 'reload', 'crouch', 'breakaway')   # 제어기 모드에서도 남는 가지의 의도 tag
V1_KEYS = ('reticle_state', 'enemy_seen', 'combat')
V1_NEAR_MS = 50
REGAIN_S = 3.0
REGAIN_DEG = 8.0
EPS_DEG = 0.1                    # M6 각도 비교의 반올림 여유
EPS_MS = 0.5                     # M6·M8 시간 비교의 반올림 여유
EVIDENCE_FAULTS = ('no_red', 'no_marker', 'no_hp', 'hit_old')
CHEVRON_STREAK = 2               # M6 갈매기표 근거(기존 U3): 연속 관측 수, 피격 뒤 시간, 정렬 각
CHEVRON_HIT_MS = 3000
CHEVRON_ALIGN_DEG = 2.0
# 제어기가 대신하는 가지의 기록 이름. 'look(기타)'에는 대신하는 회전과 경로 회전이 섞여 있어 넣지 않는다.
REPLACED_NAMES = ('engage', 'hit_turn', 'cover_turn', 'retreat', 'relocate', 'skill')


class Ev(NamedTuple):
    t: float                     # 첫 사건 기준 초
    kind: str
    data: dict


class Act(NamedTuple):
    t: float
    data: dict                   # 의도 {kind, key, ms, dx, dy, tag, ...}


Span = tuple[float, float]


# ---------------------------------------------------------------- 타임라인 읽기·구간

def read_timeline(session) -> tuple[int, list[Ev]]:
    """(첫 사건 t_ns, 세션의 timeline.jsonl 전체[빼는 구간 적용 전]). 비었으면 ValueError."""
    path = Path(session) / 'timeline.jsonl'
    with open(path, encoding='utf-8') as f:
        raw = [json.loads(line) for line in f if line.strip()]
    if not raw:
        raise ValueError(f'{path}: 사건이 없음')
    t0 = raw[0]['t_ns']
    return t0, [Ev((e['t_ns'] - t0) / 1e9, e['kind'], e.get('data') or {}) for e in raw]


def load_timeline(session) -> list[Ev]:
    return read_timeline(session)[1]


def apply_cuts(events: list[Ev], cuts: Iterable[Span]) -> list[Ev]:
    cuts = tuple(cuts)
    return [e for e in events if not any(a <= e.t <= b for a, b in cuts)]


def spans(events: list[Ev], name: str, close_open_at: Optional[float] = None) -> list[Span]:
    """<name>_start..<name>_end 구간. 끝이 없는 마지막 시작은 close_open_at이 있으면 거기서 닫고, 없으면 버린다."""
    out, start = [], None
    for e in events:
        if e.kind == name + '_start':
            start = e.t
        elif e.kind == name + '_end' and start is not None:
            out.append((start, e.t))
            start = None
    if start is not None and close_open_at is not None:
        out.append((start, close_open_at))
    return out


def kept_seconds(span: Span, cuts: Iterable[Span]) -> float:
    """구간 길이에서 빼는 구간과 겹치는 몫을 뺀 초(cuts는 서로 겹치지 않는다)."""
    a, b = span
    return max(0.0, b - a) - sum(max(0.0, min(b, d) - max(a, c)) for c, d in cuts)


def combat_windows(events: list[Ev], cuts: Iterable[Span] = ()) -> list[Span]:
    """전투 창. events는 빼기 전 전체다. 통째로 빠지는 창은 없앤다."""
    cuts = tuple(cuts)
    last = events[-1].t if events else 0.0
    return [w for w in spans(events, 'combat', last) if kept_seconds(w, cuts) > 0]


def within(t: float, windows: list[Span]) -> bool:
    return any(a <= t <= b for a, b in windows)


def acts_from(records: Iterable[tuple[float, dict]]) -> list[Act]:
    """(초, 의도 dict)에서 입력 의도(tap·hold·move, macro 제외)만 남긴다. 차례는 받은 그대로다."""
    return [Act(t, d) for t, d in records if d.get('kind') in ACT_KINDS and d.get('tag') != 'macro']


# ---------------------------------------------------------------- M1~M4(의도 목록)

def yaw_reversals(acts: list[Act]) -> list[tuple[Act, Act]]:
    """M1. input_conflicts.py:85-88."""
    yaw = [a for a in acts if a.data.get('kind') == 'move' and abs(a.data.get('dx') or 0) >= YAW_MIN]
    return [(p, q) for p, q in zip(yaw, yaw[1:])
            if q.t - p.t <= REVERSE_S and p.data['dx'] * q.data['dx'] < 0]


def move_key_reversals(acts: list[Act]) -> list[tuple[Act, Act]]:
    """M2. input_conflicts.py:89-96."""
    holds = [a for a in acts if a.data.get('kind') == 'hold' and a.data.get('key') in OPP]
    out = []
    for i, q in enumerate(holds):
        for p in reversed(holds[:i]):
            if q.t - p.t > REVERSE_S:
                break
            if p.data['key'] == OPP[q.data['key']]:
                out.append((p, q))
                break
    return out


def crouch_double_taps(acts: list[Act]) -> list[tuple[Act, Act]]:
    """M3. input_conflicts.py:81-84."""
    cs = [a for a in acts if a.data.get('key') == 'c']
    return [(p, q) for p, q in zip(cs, cs[1:]) if q.t - p.t <= CROUCH_S]


def tag_of(act: Act) -> str:
    return act.data.get('tag') or ''


def branch_namer(events: list[Ev]) -> Callable[[Act], str]:
    """기록 타임라인의 의도를 가지 이름으로 바꾸는 함수(input_conflicts.py:28-41). events는 빼는 구간을 적용한 것."""
    marks = {n: [e.t for e in events if e.kind == n] for n in ('hit_turn', 'cover_turn')}
    marks.update({n: spans(events, n) for n in ('engage', 'retreat', 'breakaway', 'relocate')})

    def name(act: Act) -> str:
        t, tag = act.t, tag_of(act)
        if tag != 'look':
            return NAMES.get(tag, tag)
        for turn in ('hit_turn', 'cover_turn'):
            if any(abs(t - x) <= 0.3 for x in marks[turn]):
                return turn
        if any(a - 0.05 <= t <= b + 0.3 for a, b in marks['engage']):
            return 'engage'
        for run in ('retreat', 'breakaway', 'relocate'):
            if any(a - 0.05 <= t <= b + 0.05 for a, b in marks[run]):
                return run
        return 'look(기타)'

    return name


def owners_per_second(acts: list[Act], owner: Callable[[Act], str] = tag_of) -> dict:
    """M4. 의도가 있는 1초 창 수, 창마다의 주인 종류 수 분포."""
    win: dict[int, set] = {}
    for a in acts:
        win.setdefault(int(a.t), set()).add(owner(a))
    sizes = [len(v) for v in win.values()]
    dist = Counter(str(n) if n < 4 else '4+' for n in sizes)
    return {'seconds': len(sizes), 'multi': sum(n >= 2 for n in sizes), 'max': max(sizes, default=0),
            'dist': {k: dist.get(k, 0) for k in ('1', '2', '3', '4+')}}


def intent_metrics(acts: list[Act], windows: list[Span],
                   branch_of: Optional[Callable[[Act], str]] = None) -> dict:
    """M1~M4를 전투 창 안(combat)과 전체(all)로 낸다. 전투 창의 쌍은 창마다 따로 찾아 창을 넘지 않는다.
    branch_of를 주면 M4에 가지 기준(branches)도 낸다. 기록·제어기 출력이 함께 쓰는 함수다."""
    per_window = [[a for a in acts if a.t >= lo and a.t <= hi] for lo, hi in windows]
    inside = [a for a in acts if within(a.t, windows)]
    out: dict = {'acts': {'combat': len(inside), 'all': len(acts)}}
    for key, fn in (('m1_yaw_reversals', yaw_reversals), ('m2_move_key_reversals', move_key_reversals),
                    ('m3_crouch_double', crouch_double_taps)):
        out[key] = {'combat': sum(len(fn(w)) for w in per_window), 'all': len(fn(acts))}
    owners = {'tags': tag_of}
    if branch_of is not None:
        owners['branches'] = branch_of
    out['m4_owners'] = {name: {'combat': owners_per_second(inside, fn), 'all': owners_per_second(acts, fn)}
                        for name, fn in owners.items()}
    return out


# ---------------------------------------------------------------- M5(기록 기준선)

def engage_baseline(events: list[Ev], windows: list[Span], cuts: Iterable[Span] = ()) -> dict:
    """M5. events는 빼기 전 전체다(구간 길이는 겹침을 빼고, 끝 사건 수는 빼는 구간 밖만 센다)."""
    cuts = tuple(cuts)
    combat_s = sum(kept_seconds(w, cuts) for w in windows)
    engage_s = 0.0
    for a, b in spans(events, 'engage', events[-1].t if events else 0.0):
        for lo, hi in windows:
            if min(b, hi) > max(a, lo):
                engage_s += kept_seconds((max(a, lo), min(b, hi)), cuts)
    ends = [e.data for e in apply_cuts(events, cuts) if e.kind == 'engage_end']
    reasons = Counter(f"halted/{d.get('by')}" if d.get('reason') == 'halted' else str(d.get('reason'))
                      for d in ends)
    lost, halted_lost = reasons.get('lost', 0), reasons.get('halted/lost', 0)
    return {'combat_s': round(combat_s, 3), 'engage_s': round(engage_s, 3),
            'engage_ratio': round(engage_s / combat_s, 4) if combat_s > 0 else None,
            'engages': len(ends), 'lost': lost, 'halted_lost': halted_lost,
            'lost_per_min': round((lost + halted_lost) * 60.0 / combat_s, 3) if combat_s > 0 else None,
            'reasons': dict(sorted(reasons.items()))}


# ---------------------------------------------------------------- M7(적대 근거 -> 첫 발사)

def _aligned(signals: dict, prefix: str, align_deg: float) -> bool:
    yaw, pitch = signals.get(prefix + '_yaw'), signals.get(prefix + '_pitch')
    return (isinstance(yaw, (int, float)) and isinstance(pitch, (int, float))
            and abs(yaw) <= align_deg and abs(pitch) <= align_deg)


def hostile_evidence(observations: Iterable[tuple[float, dict]], align_deg: float = ALIGN_DEG,
                     red_streak: int = RED_STREAK, max_gap_s: float = EVIDENCE_GAP_S) -> list[tuple[float, str]]:
    """(초, 신호 dict) 관측 열에서 [(초, 근거)]. 근거: red(빨강 연속 red_streak 관측째부터), skull(정렬된 해골),
    chevron_raw(정렬된 갈매기표, 발사 문을 거치지 않음). 청록 관측의 표시는 근거가 아니다."""
    out = []
    streak, last = 0, None
    for t, s in observations:
        reticle = s.get('reticle_state')
        if reticle == 'red':
            streak = streak + 1 if last is not None and t - last <= max_gap_s else 1
        else:
            streak = 0
        last = t
        if streak >= red_streak:
            out.append((t, 'red'))
        if reticle == 'cyan':
            continue
        if s.get('enemy_seen') is True and _aligned(s, 'enemy', align_deg):
            out.append((t, 'skull'))
        if s.get('enemy_chevron') is True and _aligned(s, 'enemy_chevron', align_deg):
            out.append((t, 'chevron_raw'))
    return out


def fire_latency(observations: list[tuple[float, dict]], acts: list[Act], windows: list[Span],
                 sources: tuple = EVIDENCE, align_deg: float = ALIGN_DEG) -> dict:
    """M7. 전투 창마다 (첫 fire 의도 시각 - 첫 근거 시각). 둘 중 하나가 없으면 delay_ms는 None이다.
    중앙값은 음수가 아닌 지연만 쓰고, 근거보다 이른 발사는 fire_first로 센다."""
    rows = []
    for lo, hi in windows:
        seen = hostile_evidence([(t, s) for t, s in observations if lo <= t <= hi], align_deg)
        first = next(((t, src) for t, src in seen if src in sources), None)
        fire = next((a.t for a in acts if lo <= a.t <= hi and tag_of(a) == 'fire'
                     and a.data.get('kind') in ('tap', 'hold')), None)
        delay = None if first is None or fire is None else int(round((fire - first[0]) * 1000))
        rows.append({'window_s': round(lo, 3),
                     'evidence_s': None if first is None else round(first[0], 3),
                     'evidence': None if first is None else first[1],
                     'fire_s': None if fire is None else round(fire, 3),
                     'delay_ms': delay})
    ok = [r['delay_ms'] for r in rows if r['delay_ms'] is not None and r['delay_ms'] >= 0]
    return {'windows': rows, 'measured': len(ok), 'median_ms': median(ok) if ok else None,
            'fire_first': sum(r['delay_ms'] is not None and r['delay_ms'] < 0 for r in rows),
            'no_evidence': sum(r['evidence_s'] is None for r in rows),
            'no_fire': sum(r['fire_s'] is None for r in rows)}


# ---------------------------------------------------------------- 실행 하나

def run_metrics(events: list[Ev], cuts: Iterable[Span] = (), align_deg: float = ALIGN_DEG) -> dict:
    """타임라인 하나(빼기 전 전체)의 기록 기준선."""
    cuts = tuple(cuts)
    kept = apply_cuts(events, cuts)
    windows = combat_windows(events, cuts)
    acts = acts_from((e.t, e.data) for e in kept if e.kind == 'intent')
    observations = [(e.t, e.data.get('signals') or {}) for e in kept if e.kind == 'observation']
    name = branch_namer(kept)
    replaced = [a for a in acts if name(a) in REPLACED_NAMES]
    return {'cuts_s': [list(c) for c in cuts],
            'm1_replaced_only': intent_metrics(replaced, windows)['m1_yaw_reversals'],
            'combat_windows_s': [[round(a, 3), round(b, 3)] for a, b in windows],
            **intent_metrics(acts, windows, name),
            'm5_engage': engage_baseline(events, windows, cuts),
            'm7_fire_latency': {
                'red_or_skull': fire_latency(observations, acts, windows, EVIDENCE, align_deg),
                'with_chevron_raw': fire_latency(observations, acts, windows, EVIDENCE_CHEVRON, align_deg)}}


def session_metrics(session, align_deg: float = ALIGN_DEG) -> dict:
    name = Path(session).resolve().name
    label, cuts = RUNS.get(name, (name, ()))
    return {'label': label, 'session': name, **run_metrics(load_timeline(session), cuts, align_deg)}


# ---------------------------------------------------------------- W3b: 재생 입력

def card_reader(card) -> Callable[[Path], dict]:
    """프레임 파일 -> 신호 dict. agent.py의 접근자 가운데 제어기·감시자가 읽는 것만 쓴다. 상태를 가지므로 구간마다 새로 만든다."""
    import numpy as np
    from PIL import Image

    from agent.perception import ammo_hud, combat_hud, enemy_marker, hit_direction, hp_number, prompt_hud
    from agent.perception.fast import _plain
    makers = ((card.enemy_marker(), enemy_marker.make_signals),
              (card.combat_hud(), lambda s: combat_hud.make_signals(s, base_dir=card.base_dir)),
              (card.hit_direction(), hit_direction.make_signals),
              (card.hp_number(), lambda s: hp_number.make_signals(s, card.base_dir)),
              (card.ammo(), lambda s: ammo_hud.make_signals(s, card.base_dir)),
              (card.prompt_hud(), lambda s: prompt_hud.make_signals(s, card.base_dir)))
    fns = [make(spec) for spec, make in makers if spec is not None]

    def read(path: Path) -> dict:
        with Image.open(path) as im:
            rgb = np.asarray(im.convert('RGB'))
        out: dict = {}
        for fn in fns:
            out.update(fn(rgb))
        return {k: _plain(v) for k, v in out.items()}

    return read


def load_targets(folder, session: str) -> Optional[list[dict]]:
    """<folder>/replay_<세션>.json의 frames[]를 신호 targets 모양으로, t_ns 순. 파일이 없으면 None."""
    path = Path(folder) / f'replay_{session}.json'
    if not path.is_file():
        return None
    doc = json.loads(path.read_text(encoding='utf-8'))
    out = [{'t_ns': f['t_ns'], 'frame_id': f.get('frame_id'), 'frame_w': f.get('frame_w'), 'frame_h': f.get('frame_h'),
            'hfov_deg': f.get('hfov_deg', doc.get('hfov_deg')), 'ms': f.get('ms'), 'items': f.get('items') or []}
           for f in doc['frames']]
    return sorted(out, key=lambda x: x['t_ns'])


def replay_segments(windows: list[Span], cuts: Iterable[Span] = (), pad: float = PAD_S) -> list[Span]:
    """처리할 구간: 전투 창 ±pad를 겹치면 합치고 빼는 구간을 도려낸다."""
    merged: list[Span] = []
    for a, b in sorted((lo - pad, hi + pad) for lo, hi in windows):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    for c, d in cuts:
        pieces = []
        for a, b in merged:
            if b < c or a > d:
                pieces.append((a, b))
                continue
            if a < c:
                pieces.append((a, c))
            if b > d:
                pieces.append((d, b))
        merged = pieces
    return merged


@contextlib.contextmanager
def _threat_on():
    """재생하는 동안만 QA_THREAT=1."""
    before = os.environ.get(ENV_ENABLE)
    os.environ[ENV_ENABLE] = '1'
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(ENV_ENABLE, None)
        else:
            os.environ[ENV_ENABLE] = before


# ---------------------------------------------------------------- W3b: 트리와 출력 싱크

class _Busy:
    """기록 돌파 구간의 대역: 늘 RUNNING이라 뒤의 mission_threat을 선점한다."""

    def start(self, ctx) -> None:
        pass

    def tick(self, ctx) -> Status:
        return Status.RUNNING

    def halt(self, ctx) -> None:
        pass


def replay_tree(card) -> BehaviorTree:
    """카드의 진짜 가지 mission_fire_hold, mission_threat에 돌파 대역을 사이에 둔 트리. QA_THREAT를 켠 안에서 부른다."""
    registry = default_registry()
    register_combat_leaves(registry)
    register_threat_leaves(registry)
    registry.register_action('replay_busy', _Busy, params=())
    task = mission_library(card).get('task_mission') or {}
    branches = {b.get('name'): b for b in task.get('children', [])}
    if 'mission_threat' not in branches:
        raise ValueError('카드에서 제어기가 켜지지 않음(mission.threat 검사와 mission.combat을 확인)')
    children = [branches['mission_fire_hold']] if 'mission_fire_hold' in branches else []
    children += [guard('replay_breakaway', cond('bb_true', path='replay_breakaway'), timeout(BUSY_MS, act('replay_busy'))),
                 branches['mission_threat']]
    return BehaviorTree(load_tree({'type': 'ReactiveFallback', 'name': 'replay', 'children': children}, registry))


class _Accept:
    """싱크 안쪽: 형식이 맞는 의도는 다 받는다."""

    def send(self, intent: Intent) -> bool:
        return intent.problem() is None

    def release_all(self) -> None:
        pass

    def stopped(self) -> bool:
        return False


class ReplayActuator(TrackingActuator):
    """제어기 출력 싱크. 의도 기록(기한만 늘린 hold는 적지 않음)과 눌린 키는 실행 때의 TrackingActuator 그대로이고,
    몸 yaw(body_dx)와 마지막 회전 시각(body_look_ns)은 기록 값이다. M6·M8용으로 틱의 시점 이동, 발사 키 누름, 좌우 동시 누름을 센다."""

    def __init__(self, emit, clock, fire_key: str, side_keys: set, before_fire: Callable, after_move: Callable) -> None:
        super().__init__(_Accept(), emit, clock)
        self.body_dx = 0
        self.body_look_ns = -10**18
        self.cum_dy = 0
        self.moves: list[Intent] = []                 # 이번 틱의 시점 이동
        self.press_ms: list[float] = []               # 끝난 발사 키 누름의 길이
        self.press: Optional[tuple[int, int]] = None  # 누르는 중인 (시작, 기한)
        self.last_press_end: Optional[int] = None
        self.both_sides = 0
        self._fire_key, self._sides = fire_key, side_keys
        self._before_fire, self._after_move = before_fire, after_move

    @property
    def look_dx_total(self) -> int:
        return self.body_dx

    def send(self, intent: Intent) -> bool:
        if intent.tag == 'fire' and intent.kind in ('tap', 'hold'):
            self._before_fire(intent)
        ok = super().send(intent)
        self.last_look_ns = self.body_look_ns         # 프레임에 반영된 것은 기록된 회전이다
        if not ok:
            return False
        if intent.kind == 'move':
            self.moves.append(intent)
            self.cum_dy += intent.dy
            self._after_move()
        elif intent.key == self._fire_key:
            self._press(intent, self._clock())
        if len(self._sides) == 2 and self._sides <= self.held(self._clock()):
            self.both_sides += 1
        return True

    def release_all(self) -> None:
        self.close_press(self._clock())
        super().release_all()

    def pressed(self, now: int) -> tuple[bool, Optional[int]]:
        """(발사 키를 누르는 중인가, 마지막 누름이 끝난 시각)."""
        if self.press is None:
            return False, self.last_press_end
        return (True, self.last_press_end) if now < self.press[1] else (False, self.press[1])

    def close_press(self, now: int) -> None:
        if self.press is None:
            return
        start, deadline = self.press
        self.last_press_end = min(now, deadline)
        self.press_ms.append((self.last_press_end - start) / 1e6)
        self.press = None

    def _press(self, intent: Intent, now: int) -> None:
        if intent.kind == 'release':
            self.close_press(now)
            return
        deadline = now + int(intent.ms * 1_000_000)
        if self.press is not None and now < self.press[1]:    # 같은 키를 다시 누르면 기한만 늘어난다
            self.press = (self.press[0], deadline)
            return
        self.close_press(now)
        self.press = (now, deadline)


# ---------------------------------------------------------------- W3b: M6

def fire_violations(ctx, cfg: dict, kind: str, *, moved: tuple = (0.0, 0.0), turn_deg: float = 0.0, pressed: bool = False,
                    since_end_ms: Optional[float] = None, since_fire_ms: Optional[float] = None,
                    dets: tuple = ()) -> list[str]:
    """발사 명령(kind 'hold'|'tap') 순간의 입력을 설계 §3.7로 다시 본 위반 이름. 어댑터의 hold_ok·tap_ok는 보지 않는다.
    moved: 프레임 뒤에 돈 (yaw, pitch). turn_deg: 같은 틱에 보낸 회전. dets: 이 관측 프레임의 각으로 옮긴 [(yaw, pitch, score, box)].
    no_red·no_marker는 발사 근거(조준선 빨강, 게임 적 표시 해골) 밖의 발사다."""
    signals = _signals(ctx)
    out = []
    checks = (('not_gameplay', not _can_fire(ctx)), ('stale_frame', not _frame_fresh(ctx)), ('dead', _hp_dead(ctx)),
              ('ammo', _ammo_empty(ctx) or _ammo_reloading(ctx)), ('safety_gate', fire_block(ctx) is not None),
              ('cyan', _cyan_blocked(ctx, cfg)), ('cyan_lock', _cyan_locked(ctx, cfg) and not _red_unlocks(ctx, cfg)),
              ('turn', turn_deg > threat.FIRE_TURN_DEG + EPS_DEG), ('pressing', pressed))
    out += [name for name, bad in checks if bad]
    if kind == 'hold':
        obs = ctx.snap.get('obs')
        streak = ctx.bb.get('reticle_red_streak') or {}
        need = cfg['reticle_streak']
        if (need is None or signals.get('reticle_state') != 'red' or obs is None
                or streak.get('frame_id') != obs.frame_id or (streak.get('n') or 0) < need):
            out.append('no_red')
        if since_end_ms is not None and cfg['fire_hold'] is not None and since_end_ms < cfg['fire_hold']['gap_ms'] - EPS_MS:
            out.append('hold_gap')
        return out
    skull = signals.get('enemy_seen') is True
    prefix = 'enemy' if skull else 'enemy_chevron'
    track, obs = ctx.bb.get('chevron_track') or {}, ctx.snap.get('obs')
    if not skull and not (signals.get('enemy_chevron') is True and obs is not None and track.get('frame_id') == obs.frame_id
                          and (track.get('n') or 0) >= CHEVRON_STREAK):
        out.append('no_marker')
    else:
        if not skull:
            hp, hit = signals.get('hp'), ctx.bb.get('hit_ns')
            if not isinstance(hp, (int, float)):
                out.append('no_hp')
            if not isinstance(hit, (int, float)) or not 0 <= (ctx.now_ns - hit) / 1e6 <= CHEVRON_HIT_MS:
                out.append('hit_old')
        aims = [(signals.get(prefix + '_yaw'), signals.get(prefix + '_pitch'))]
        i = _attach(signals, prefix + '_x', prefix + '_y', list(dets), set()) if skull else None
        if i is not None:                             # 박스에 붙은 해골은 박스의 조준점을 겨눈다(§3.3)
            aims.append(dets[i][:2])
        limit = (cfg['align_deg'] if skull else min(cfg['align_deg'], CHEVRON_ALIGN_DEG)) + EPS_DEG
        if not any(isinstance(y, (int, float)) and isinstance(p, (int, float))
                   and abs(y - moved[0]) <= limit and abs(p - moved[1]) <= limit for y, p in aims):
            out.append('marker_off')
    if since_fire_ms is not None and since_fire_ms < cfg['fire_interval_ms'] - EPS_MS:
        out.append('tap_interval')
    return out


# ---------------------------------------------------------------- W3b: 재생

class _Tick(NamedTuple):
    t: float
    running: bool
    track: bool
    hostile: bool                # 해골이나 조준선 빨강이 보인 관측


class ControllerReplay:
    """세션 하나의 제어기 재생. segment()를 구간마다 부르고 결과를 모은다. QA_THREAT를 켠 안에서 쓴다."""

    def __init__(self, card, t0_ns: int, events: list[Ev], frames_dir, targets: Optional[list[dict]],
                 lag_ms: float = LAG_MS) -> None:
        self.card, self.t0 = card, t0_ns
        self.frames_dir = Path(frames_dir)
        self.lag_ns = int(lag_ms * 1_000_000)
        self.params = threat.Params.from_spec(threat_clause(card) or {})
        self.upd = float((card.control('look') or {}).get('units_per_degree') or 1.0)
        self.frame_ids = sorted((fid, t) for t, fid in (_parse(p) for p in list_frames(self.frames_dir, 0, 10**19)))
        if not self.frame_ids:
            raise ValueError(f'{self.frames_dir}: 프레임이 없음')
        self._frame_t = dict(self.frame_ids)
        self.beliefs = [(self.ns(e.t), Belief(e.data['to'], e.data['state_class'], self.ns(e.t), e.data.get('version', 0),
                                              e.data.get('confidence', 1.0)))
                        for e in events if e.kind == 'belief_change']
        self.views = [(self.ns(e.t), e.data) for e in events if e.kind == 'view']
        total, self.look_t, self.look_total = 0, [], []
        for e in events:
            if e.kind == 'input_sent' and e.data.get('key') is None and e.data.get('dx'):
                total += int(e.data['dx'])
                self.look_t.append(self.ns(e.t))
                self.look_total.append(total)
        self.breakaway = spans(events, 'breakaway', events[-1].t)
        self.targets = targets
        self._target_t = [x['t_ns'] for x in targets or ()]
        # 결과
        self.intents: list[tuple[float, dict]] = []
        self.events: list[Ev] = []
        self.ticks: list[_Tick] = []
        self.fires: list[dict] = []
        self.looks_per_frame: Counter = Counter()
        self.press_ms: list[float] = []
        self.both_sides = 0
        self.processed: dict[int, tuple[int, dict]] = {}   # frame_id -> (t_ns, 재계산 신호)
        self.observations: list[tuple[float, dict]] = []   # (프레임 시각 초, 재계산 신호)
        self.fusion: dict[int, tuple[float, bool]] = {}    # 해골이 보인 관측 frame_id -> (틱 초, 박스에 붙음)
        self.bt_errors = 0
        self.last_error: Optional[str] = None

    def ns(self, t: float) -> int:
        return self.t0 + int(round(t * 1e9))

    def sec(self, t_ns: int) -> float:
        return (t_ns - self.t0) / 1e9

    def segment(self, lo: float, hi: float, tick_times: list[float], read: Callable[[Path], dict]) -> None:
        """구간 하나. 블랙보드·감시자·트리·싱크는 새것이다."""
        card = self.card
        frames = [(*_parse(p), p) for p in list_frames(self.frames_dir, self.ns(lo), self.ns(hi))]
        bb = Blackboard({'blocked': False, 'forbidden': False})
        monitor = MissionMonitor(card, null_emit)
        tree = replay_tree(card)
        fire_key = card.mission()['combat']['fire_key']
        sides = {c['key'] for c in (card.control('left'), card.control('right')) if c and c.get('key')}
        self.now = self.ns(lo)
        self.sink = ReplayActuator(self._on_intent, lambda: self.now, fire_key, sides, self._before_fire, self._mark)
        self.poses: list[tuple[int, float, int]] = []      # 어댑터의 고리 버퍼와 같은 (시각, 몸 yaw, 제어기 세로 이동 합)
        self._last_fire_ns: Optional[int] = None
        self._ctx: Optional[TickContext] = None
        services = {'card': card}
        i_frame = i_view = 0
        current = None
        for t in tick_times:
            self.now = now = self.ns(t)
            while i_frame < len(frames) and frames[i_frame][0] <= now - self.lag_ns:
                frame_ns, fid, path = frames[i_frame]
                current = (frame_ns, fid, read(path))
                self.processed[fid] = (frame_ns, current[2])
                self.observations.append((self.sec(frame_ns), current[2]))
                i_frame += 1
            if current is None:
                continue
            k = bisect_right(self.beliefs, now, key=lambda b: b[0]) - 1
            belief = self.beliefs[k][1] if k >= 0 else Belief('unknown', 'unknown', 0, 0, 0.0)
            while i_view < len(self.views) and self.views[i_view][0] <= now:
                self._put_view(bb, *self.views[i_view])
                i_view += 1
            j = bisect_right(self.look_t, now) - 1
            self.sink.body_dx = self.look_total[j] if j >= 0 else 0
            self.sink.body_look_ns = self.sink.last_look_ns = self.look_t[j] if j >= 0 else -10**18
            frame_ns, fid, signals = current
            if self.targets is not None:
                m = bisect_right(self._target_t, frame_ns) - 1
                if m >= 0:
                    signals = {**signals, 'targets': self.targets[m]}
            obs = Observation(frame_ns, fid, belief.state, belief.confidence, signals)
            breaking = any(a <= t <= b for a, b in self.breakaway)
            bb.update({'obs': obs, 'belief': belief, 'frame_age_ms': (now - frame_ns) / 1e6,
                       'forbidden': bool(card.is_forbidden(belief.state)), 'replay_breakaway': breaking})
            monitor.update(bb.snapshot(), now, bb)
            self.sink.moves = []
            self._ended = False
            self._mark()
            self._ctx = TickContext(bb, bb.snapshot(), now, self.sink, self._on_event, services)
            tree.tick(self._ctx)
            if not self._ended and self.sink.moves:           # halt의 세로 되돌리기는 관측에 대한 시점 명령이 아니다
                self.looks_per_frame[fid] += look_commands(self.sink.moves)
            state = bb.get('threat_ctrl') or {}
            running = state.get('running') is True
            self.ticks.append(_Tick(t, running, running and state.get('track_id') is not None,
                                    signals.get('enemy_seen') is True or signals.get('reticle_state') == 'red'))
            if signals.get('enemy_seen') is True and fid not in self.fusion:
                dets = self._frame_dets(signals, obs)
                self.fusion[fid] = (t, _attach(signals, 'enemy_x', 'enemy_y', dets, set()) is not None)
        if self._ctx is not None:
            tree.halt(TickContext(bb, bb.snapshot(), self.now, self.sink, self._on_event, services))
        self.sink.close_press(self.now)
        self.press_ms += self.sink.press_ms
        self.both_sides += self.sink.both_sides
        self.bt_errors += tree.error_count
        if tree.last_error is not None:
            self.last_error = f"{tree.last_error['type']}: {tree.last_error['message']}"

    def _put_view(self, bb, event_ns: int, data: dict) -> None:
        """기록 view 사건을 블랙보드에. 시각은 그 프레임의 시각(저장 안 됐으면 사건 시각 - 추론 ms)."""
        fid = data.get('frame_id')
        t_ns = self._frame_t.get(fid, event_ns - int((data.get('ms') or 0) * 1_000_000))
        bb.update({'view': {'t_ns': int(t_ns), 'frame_id': fid, 'strips': data.get('strips')},
                   **{key: data.get(key) for key in ('front_blocked', 'side_open_left', 'side_open_right')}})

    def _mark(self) -> None:
        self.poses.append((self.now, self.sink.look_dx_total / self.upd, self.sink.cum_dy))

    def _pose_at(self, t_ns: float) -> tuple[float, int]:
        for t, yaw, dy in reversed(self.poses):
            if t <= t_ns:
                return yaw, dy
        return self.poses[0][1], self.poses[0][2]

    def _on_intent(self, src: str, kind: str, data: dict) -> None:
        if kind == 'intent':
            self.intents.append((self.sec(self.now), data))

    def _on_event(self, src: str, kind: str, data: dict) -> None:
        self.events.append(Ev(self.sec(self.now), kind, dict(data)))
        if kind == 'ctrl_start':
            del self.poses[:-1]                               # 어댑터는 시작할 때 자세 버퍼를 비운다
        elif kind == 'ctrl_end':
            self._ended = True

    def _frame_dets(self, signals: dict, obs) -> list:
        """어댑터처럼 탐지의 각과 박스를 관측 프레임으로 옮긴다."""
        t_det, dets = _detections(signals, obs, self.params.max_age_ms)
        if not dets:
            return []
        lag_ns = int(self.params.lag_ms * 1_000_000)
        per_pitch = self.upd * _config(self._ctx)['pitch_scale']     # 세로 1도의 마우스 단위
        yaw_frame, dy_frame = self._pose_at(obs.t_ns - lag_ns)
        yaw_det, dy_det = self._pose_at(t_det - lag_ns)
        dyaw, dpitch = yaw_det - yaw_frame, (dy_det - dy_frame) / per_pitch
        hfov = self.params.hfov_deg
        return [(y + dyaw, p + dpitch, score, _shift_box(box, dyaw, dpitch, hfov)) for y, p, score, box in dets]

    def _before_fire(self, intent: Intent) -> None:
        ctx, now = self._ctx, self.now
        cfg, obs = _config(ctx), ctx.snap.get('obs')
        lag_ns = int(self.params.lag_ms * 1_000_000)
        per_pitch = self.upd * cfg['pitch_scale']             # 세로 1도의 마우스 단위
        yaw_frame, dy_frame = self._pose_at(obs.t_ns - lag_ns)
        moved = (self.sink.look_dx_total / self.upd - yaw_frame, (self.sink.cum_dy - dy_frame) / per_pitch)
        dets = self._frame_dets(_signals(ctx), obs)
        turn = math.hypot(sum(m.dx for m in self.sink.moves) / self.upd, sum(m.dy for m in self.sink.moves) / per_pitch)
        pressed, end = self.sink.pressed(now)
        reasons = fire_violations(ctx, cfg, intent.kind, moved=moved, turn_deg=turn, pressed=pressed,
                                  since_end_ms=None if end is None else (now - end) / 1e6,
                                  since_fire_ms=None if self._last_fire_ns is None else (now - self._last_fire_ns) / 1e6,
                                  dets=tuple(dets))
        self._last_fire_ns = now
        self.fires.append({'t': round(self.sec(now), 3), 'mode': intent.kind, 'frame_id': obs.frame_id,
                           'violations': reasons})


# ---------------------------------------------------------------- W3b: 지표

def track_metrics(ticks: list, events: list[Ev], windows: list[Span], combat_s: float) -> dict:
    """M5(제어기). 비율은 전투 창 안의 틱, 사건 수는 전투 창 안의 ctrl_track이다."""
    inside = [x for x in ticks if within(x.t, windows)]
    tracks = [e for e in events if e.kind == 'ctrl_track']
    seen = Counter(e.data.get('kind') for e in tracks if within(e.t, windows))
    news = [e for e in tracks if e.data.get('kind') == 'new']
    regained = sum(any(0 <= n.t - d.t <= REGAIN_S
                       and abs((n.data['world_yaw'] - d.data['world_yaw'] + 180.0) % 360.0 - 180.0) <= REGAIN_DEG
                       for n in news)
                   for d in tracks if d.data.get('kind') == 'drop' and within(d.t, windows))

    def ratio(name: str) -> Optional[float]:
        return round(sum(getattr(x, name) for x in inside) / len(inside), 4) if inside else None

    def per_min(n: int) -> Optional[float]:
        return round(n * 60.0 / combat_s, 3) if combat_s > 0 else None

    return {'ticks': len(inside), 'running_ratio': ratio('running'), 'track_ratio': ratio('track'),
            'hostile_ratio': ratio('hostile'), 'new': seen.get('new', 0), 'drops': seen.get('drop', 0),
            'switches': seen.get('switch', 0), 'reacquires': seen.get('reacquire', 0), 'regained_after_drop': regained,
            'drops_per_min': per_min(seen.get('drop', 0)), 'switches_per_min': per_min(seen.get('switch', 0))}


def gate_metrics(fires: list[dict]) -> dict:
    """M6. violations는 위반이 하나라도 있는 명령 수, outside_evidence는 발사 근거 밖의 명령 수."""
    reasons = Counter(r for f in fires for r in f['violations'])
    return {'commands': len(fires), 'modes': dict(Counter(f['mode'] for f in fires)),
            'violations': sum(bool(f['violations']) for f in fires),
            'outside_evidence': sum(any(r in EVIDENCE_FAULTS for r in f['violations']) for f in fires),
            'reasons': dict(reasons), 'bad': [f for f in fires if f['violations']]}


def look_commands(moves: list) -> int:
    """한 틱의 이동 의도를 시점 명령 수로 센다. _send_look이 MAX_MOVE를 넘는 가로를 나눈 조각(|dx| = MAX_MOVE, dy = 0)은
    뒤 의도와 한 명령이다."""
    return sum(not (i and abs(moves[i - 1].dx) == MAX_MOVE and moves[i - 1].dy == 0) for i in range(len(moves)))


def invariant_metrics(looks_per_frame: Counter, both_sides: int, press_ms: list[float]) -> dict:
    """M8."""
    looks = sum(n > 1 for n in looks_per_frame.values())
    long = sum(ms > MAX_FIRE_HOLD_MS + EPS_MS for ms in press_ms)
    return {'violations': looks + both_sides + long, 'frames_with_two_looks': looks,
            'max_looks_per_frame': max(looks_per_frame.values(), default=0), 'both_side_keys': both_sides,
            'presses': len(press_ms), 'max_press_ms': round(max(press_ms, default=0.0), 1), 'long_presses': long}


def signal_agreement(recorded: list[tuple[int, dict]], processed: dict, frame_ids: list[tuple[int, int]]) -> dict:
    """V1. recorded: 기록 관측 (frame_id, 신호). processed: frame_id -> (t_ns, 재계산 신호). frame_ids: 저장 프레임 (id, t_ns) id 순.
    저장 안 된 기록 프레임의 시각은 이웃 저장 프레임 사이를 id로 보간한다."""
    by_time = sorted(processed.values(), key=lambda v: v[0])
    times = [t for t, _ in by_time]
    ids = [i for i, _ in frame_ids]
    agree, total = Counter(), Counter()
    match = Counter({'exact': 0, 'near': 0, 'unmatched': 0})
    for fid, signals in recorded:
        found = processed.get(fid)
        if found is not None:
            match['exact'] += 1
        else:
            k = bisect_left(ids, fid)
            if 0 < k < len(ids) and times:
                (i0, t0), (i1, t1) = frame_ids[k - 1], frame_ids[k]
                guess = t0 + (t1 - t0) * (fid - i0) / (i1 - i0)
                m = bisect_left(times, guess)
                best = min(by_time[max(0, m - 1):m + 1], key=lambda v: abs(v[0] - guess))
                found = best if abs(best[0] - guess) <= V1_NEAR_MS * 1_000_000 else None
            match['near' if found is not None else 'unmatched'] += 1
        if found is None:
            continue
        for key in V1_KEYS:
            if key in signals:
                total[key] += 1
                agree[key] += signals[key] == found[1].get(key)
    return {**dict(match), 'signals': {k: {'n': total[k], 'agree': agree[k],
                                           'rate': round(agree[k] / total[k], 4) if total[k] else None}
                                       for k in V1_KEYS}}


def controller_session(session, card, targets_dir=None, lag_ms: float = LAG_MS, align_deg: float = ALIGN_DEG,
                       reader_factory: Optional[Callable[[], Callable[[Path], dict]]] = None) -> dict:
    """세션 하나를 제어기로 재생하고 기록 기준선과 함께 낸다. reader_factory()는 프레임 경로 -> 신호 함수(기본 card_reader)."""
    name = Path(session).resolve().name
    label, cuts = RUNS.get(name, (name, ()))
    t0, events = read_timeline(session)
    kept = apply_cuts(events, cuts)
    windows = combat_windows(events, cuts)
    baseline = run_metrics(events, cuts, align_deg)
    recorded = acts_from((e.t, e.data) for e in kept if e.kind == 'intent')
    targets = None if targets_dir is None else load_targets(targets_dir, name)
    replay = ControllerReplay(card, t0, events, Path(session) / 'frames', targets, lag_ms)
    segments = replay_segments(windows, cuts)
    with _threat_on():
        for lo, hi in segments:
            ticks = [e.t for e in kept if e.kind == 'tick_stats' and lo <= e.t <= hi]
            replay.segment(lo, hi, ticks, reader_factory() if reader_factory else card_reader(card))
    acts = acts_from(replay.intents)
    combat_s = baseline['m5_engage']['combat_s']
    side = [a for a in recorded if tag_of(a) in SIDE_TAGS]
    merged = sorted((a for a in acts + side if within(a.t, windows)), key=lambda a: a.t)

    def latency(fire_acts: list[Act]) -> dict:
        return {'red_or_skull': fire_latency(replay.observations, fire_acts, windows, EVIDENCE, align_deg),
                'with_chevron_raw': fire_latency(replay.observations, fire_acts, windows, EVIDENCE_CHEVRON, align_deg)}

    def fire_count(fire_acts: list[Act]) -> dict:
        return dict(Counter(a.data['kind'] for a in fire_acts
                            if tag_of(a) == 'fire' and a.data['kind'] in ('tap', 'hold') and within(a.t, windows)))

    observed = [(e.data.get('frame_id'), e.data.get('signals') or {}) for e in kept
                if e.kind == 'observation' and within(e.t, segments)]
    fusion = [ok for t, ok in replay.fusion.values() if within(t, windows)]
    control = {**intent_metrics(acts, windows),
               'm4_with_side': owners_per_second(merged),
               'fires': fire_count(acts),
               'm5_track': track_metrics(replay.ticks, replay.events, windows, combat_s),
               'm6_gate': gate_metrics(replay.fires),
               'm7_fire_latency': latency(acts),
               'm8_invariants': invariant_metrics(replay.looks_per_frame, replay.both_sides, replay.press_ms),
               'ctrl_end_reasons': dict(Counter(e.data.get('reason') for e in replay.events if e.kind == 'ctrl_end')),
               'bt_errors': replay.bt_errors, 'last_error': replay.last_error}
    return {'label': label, 'session': name, 'lag_ms': lag_ms,
            'targets': None if targets is None else str(Path(targets_dir) / f'replay_{name}.json'),
            'segments_s': [[round(a, 3), round(b, 3)] for a, b in segments],
            'frames_processed': len(replay.processed),
            'baseline': {**baseline, 'fires': fire_count(recorded), 'm7_same_observations': latency(recorded)},
            'controller': control,
            'v1_signal_agreement': signal_agreement(observed, replay.processed, replay.frame_ids),
            'v2_fusion': {'skull': len(fusion), 'fused': None if targets is None else sum(fusion),
                          'rate': round(sum(fusion) / len(fusion), 4) if targets is not None and fusion else None}}


# ---------------------------------------------------------------- 출력

def _owner(m: dict) -> str:
    return f"{m['multi']} of {m['seconds']} (max {m['max']})"


def _counts(m: dict) -> str:
    return ', '.join(f'{k} {v}' for k, v in sorted(m.items(), key=lambda kv: str(kv[0]))) or '0'


def controller_markdown(runs: list[dict]) -> str:
    def b(r):
        return r['baseline']

    def c(r):
        return r['controller']

    def none(r):
        return '-'

    def combat(key):
        return (lambda r: b(r)[key]['combat']), (lambda r: c(r)[key]['combat'])

    def v1(r):
        got = r['v1_signal_agreement']['signals']
        return ' / '.join(f"{got[k]['rate']} (n {got[k]['n']})" for k in V1_KEYS)

    def gate(r):
        m = c(r)['m6_gate']
        return f"{m['violations']} of {m['commands']} (근거 밖 {m['outside_evidence']}; {_counts(m['reasons'])})"

    def invariants(r):
        m = c(r)['m8_invariants']
        return (f"{m['violations']} (시점 2회 이상 {m['frames_with_two_looks']}, 좌우 동시 {m['both_side_keys']}, "
                f"누름 최대 {m['max_press_ms']} ms)")

    rows = [
        ('처리 프레임 / 전투 창 틱', none, lambda r: f"{r['frames_processed']} / {c(r)['m5_track']['ticks']}"),
        ('탐지기', none, lambda r: '있음' if r['targets'] else '없음(HUD만)'),
        ('입력 의도 수(전투)', *combat('acts')),
        ('M1 좌우 반전(전투)', *combat('m1_yaw_reversals')),
        ('M1 좌우 반전(전투, 대신하는 가지만)', lambda r: b(r)['m1_replaced_only']['combat'], none),
        ('M2 w<->s·a<->d 1초(전투)', *combat('m2_move_key_reversals')),
        ('M3 c 두 번 2초(전투)', *combat('m3_crouch_double')),
        ('M4 tag 2종 이상 1초 창(전투)', lambda r: _owner(b(r)['m4_owners']['tags']['combat']),
         lambda r: _owner(c(r)['m4_owners']['tags']['combat'])),
        ('M4 제어기 + 남는 곁가지', none, lambda r: _owner(c(r)['m4_with_side'])),
        ('M5 engage 시간 비율 / 트랙 보유 틱 비율', lambda r: b(r)['m5_engage']['engage_ratio'],
         lambda r: f"{c(r)['m5_track']['track_ratio']} (도는 중 {c(r)['m5_track']['running_ratio']})"),
        ('M5 lost/분 / 트랙 끊김/분', lambda r: b(r)['m5_engage']['lost_per_min'],
         lambda r: c(r)['m5_track']['drops_per_min']),
        ('M5 다시 잡기(끊긴 뒤 새 트랙 / 같은 트랙)', none,
         lambda r: f"{c(r)['m5_track']['regained_after_drop']} / {c(r)['m5_track']['reacquires']}"),
        ('M5 표적 전환/분', none, lambda r: c(r)['m5_track']['switches_per_min']),
        ('M5 해골·빨강이 보인 틱 비율', none, lambda r: c(r)['m5_track']['hostile_ratio']),
        ('발사 의도(전투)', lambda r: _counts(b(r)['fires']), lambda r: _counts(c(r)['fires'])),
        ('M6 발사 문 위반', none, gate),
        ('M7 근거(빨강·해골) -> 첫 발사 ms(같은 관측 열)', lambda r: _latency(b(r)['m7_same_observations']['red_or_skull']),
         lambda r: _latency(c(r)['m7_fire_latency']['red_or_skull'])),
        ('M7 갈매기표(문 없음) 포함 ms', lambda r: _latency(b(r)['m7_same_observations']['with_chevron_raw']),
         lambda r: _latency(c(r)['m7_fire_latency']['with_chevron_raw'])),
        ('M8 불변식 위반', none, invariants),
        ('V1 일치율(reticle / enemy_seen / combat)', none, v1),
        ('V2 해골-탐지 박스 융합율', none,
         lambda r: (f"- (해골 관측 {r['v2_fusion']['skull']})" if r['v2_fusion']['rate'] is None
                    else f"{r['v2_fusion']['rate']} ({r['v2_fusion']['fused']}/{r['v2_fusion']['skull']})")),
        ('ctrl_end 이유', none, lambda r: _counts(c(r)['ctrl_end_reasons'])),
        ('BT 오류', none, lambda r: f"{c(r)['bt_errors']} {c(r)['last_error'] or ''}".strip()),
    ]
    head = [f"{r['label']} {side}" for r in runs for side in ('기준선', '제어기')]
    lines = ['# 위협 대응 제어기 재생(열린 고리, 전투 창, macro 제외)', '',
             '| 항목 | ' + ' | '.join(head) + ' |', '|---|' + '---|' * len(head)]
    lines += [f"| {name} | " + ' | '.join(str(f(r)) for r in runs for f in (base, ctrl)) + ' |'
              for name, base, ctrl in rows]
    lines += ['', '제어기 열은 제어기 출력만 센다(돌파·곁가지 시점 이동 없음, 세로 자세는 제어기의 가상 누적): 반전 수는 하한이다.']
    lines += ['', '세션: ' + '; '.join(f"{r['label']} {r['session']} (지각 지연 {r['lag_ms']:g} ms)" for r in runs)]
    return '\n'.join(lines) + '\n'


def _pair(m: dict) -> str:
    return f"{m['combat']} / {m['all']}"


def _owners(m: dict) -> str:
    return ' / '.join(f"{m[k]['multi']} of {m[k]['seconds']} (max {m[k]['max']})" for k in ('combat', 'all'))


def _latency(m: dict) -> str:
    each = ', '.join('-' if r['delay_ms'] is None else str(r['delay_ms']) for r in m['windows'])
    mid = '-' if m['median_ms'] is None else f"{m['median_ms']:g}"
    return f"중앙값 {mid} [{each}] 발사 먼저 {m['fire_first']}"


def markdown(runs: list[dict]) -> str:
    rows = [
        ('세션', lambda r: r['session']),
        ('전투 창 수', lambda r: len(r['combat_windows_s'])),
        ('전투 시간 s', lambda r: r['m5_engage']['combat_s']),
        ('입력 의도 수(전투 / 전체)', lambda r: _pair(r['acts'])),
        ('M1 좌우 반전(전투 / 전체)', lambda r: _pair(r['m1_yaw_reversals'])),
        ('M2 w<->s·a<->d 1초(전투 / 전체)', lambda r: _pair(r['m2_move_key_reversals'])),
        ('M3 c 두 번 2초(전투 / 전체)', lambda r: _pair(r['m3_crouch_double'])),
        ('M4 tag 2종 이상 1초 창(전투 / 전체)', lambda r: _owners(r['m4_owners']['tags'])),
        ('M4 가지 2개 이상 1초 창(전투 / 전체)', lambda r: _owners(r['m4_owners']['branches'])),
        ('M5 engage 합 s / 전투 시간', lambda r: f"{r['m5_engage']['engage_s']} ({r['m5_engage']['engage_ratio']})"),
        ('M5 engage 끝 수', lambda r: r['m5_engage']['engages']),
        ('M5 lost / halted(lost)', lambda r: f"{r['m5_engage']['lost']} / {r['m5_engage']['halted_lost']}"),
        ('M5 lost 합/분', lambda r: r['m5_engage']['lost_per_min']),
        ('M7 근거(빨강·해골) -> 첫 발사 ms', lambda r: _latency(r['m7_fire_latency']['red_or_skull'])),
        ('M7 갈매기표(문 없음) 포함 ms', lambda r: _latency(r['m7_fire_latency']['with_chevron_raw'])),
    ]
    lines = ['# 위협 대응 재생 기준선(기록 타임라인, macro 제외)', '',
             '| 항목 | ' + ' | '.join(r['label'] for r in runs) + ' |', '|---|' + '---|' * len(runs)]
    lines += [f'| {name} | ' + ' | '.join(str(f(r)) for r in runs) + ' |' for name, f in rows]
    lines += ['', '뺀 구간(첫 사건 기준 초): '
              + '; '.join(f"{r['label']} " + (', '.join(f'{a:g}~{b:g}' for a, b in r['cuts_s']) or '없음')
                          for r in runs)]
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- 명령줄

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='agent.spikes.threat_replay', description='위협 대응 재생 기준선 지표')
    ap.add_argument('sessions', nargs='+', help='세션 폴더(timeline.jsonl, --controller는 frames/도)')
    ap.add_argument('--align-deg', type=float, default=ALIGN_DEG, help='M7 정렬 판정 각도')
    ap.add_argument('--controller', action='store_true', help='저장 프레임을 제어기에 재생한다')
    ap.add_argument('--targets', help='--controller: 탐지 결과 replay_<세션>.json이 있는 폴더')
    ap.add_argument('--card', default=str(CARD_PATH), help='--controller: gamecard.json')
    ap.add_argument('--lag-ms', type=float, default=LAG_MS, help='--controller: 지각 지연')
    ap.add_argument('--out', help='결과 JSON 파일(없으면 쓰지 않는다)')
    ap.add_argument('--md', help='표 markdown 파일(없으면 쓰지 않는다)')
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.controller:
            card = GameCard.load(args.card)
            runs = [controller_session(s, card, args.targets, args.lag_ms, args.align_deg) for s in args.sessions]
            table = controller_markdown(runs)
        else:
            runs = [session_metrics(s, args.align_deg) for s in args.sessions]
            table = markdown(runs)
        if args.out:
            Path(args.out).write_text(json.dumps({'runs': runs}, ensure_ascii=False, indent=2), encoding='utf-8')
        if args.md:
            Path(args.md).write_text(table, encoding='utf-8')
    except (ValueError, KeyError, OSError) as exc:
        print(f'threat_replay: {exc}', file=sys.stderr)
        return 2
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    print(table, end='')
    return 0


if __name__ == '__main__':
    sys.exit(main())
