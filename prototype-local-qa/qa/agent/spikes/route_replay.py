"""미니맵 경로 따라가기 제어기를 녹화 프레임으로 재생해 지표를 내는 오프라인 도구(열린 고리 재생).

prototype-local-qa/qa 에서:

  ..\\.venv\\Scripts\\python -m agent.spikes.route_replay --session <세션 폴더> --card <gamecard.json>
        [--tick-hz 10 ...] [--obs-lag-ms 0] [--limit N] [--out 결과.json]

세션의 frames/*.jpg를 시간순으로 읽어 프레임마다 detect_route를 한 번씩만 돌리고, 틱 주기(--tick-hz, 여러 번 줄 수 있다)마다
두 팔을 같은 입력으로 돌린다. 틱은 첫 프레임 시각부터 마지막 프레임 시각까지 1/tick_hz 간격이고, 각 틱의 관측은
"틱 시각 - obs_lag_ms 이하의 가장 최근 프레임"이다. 가상 시계를 쓰므로 실제 시간을 기다리지 않는다.
  leaf       BT 잎 FollowMinimapRoute. 루트 트리의 가드를 흉내 낸다(보이면 start 후 tick, 안 보이면 halt, SUCCESS·FAILURE 뒤엔 다시 start).
  route_slm  비교군 구동기 RouteSlmAgent(advisor 없음). 틱마다 그 틱의 프레임으로 조향한다. 그 프레임의 썸네일이 막힘(끼임) 판정에 들어간다.

열린 고리다: 녹화된 화면은 재생 중의 조향에 반응하지 않는다. 그래서 결과는 실제보다 보수적이고, 두 팔을 같은 조건에서
견주는 데 쓴다. 팔마다 센다(판정 가능 틱은 그 틱의 입력을 반영한 뒤 본다).
  moves                   시점 이동(move, dx != 0) 수.
  flips                   연속한 두 move의 dx 부호가 다른 횟수.
  max_moves_per_frame     한 관측 프레임에 대한 move 수의 최댓값.
  jumps, switches         leaf는 route_stats, route_slm은 route_jumps(switches는 없어 null).
  alt                     leaf만. 주 판독과 다른 갈래를 따른 조향 수(route_stats). 카드에 branch_ring_px가 없으면 늘 0.
  judgeable_ratio         판정 가능 틱 비율. 판정 가능 = forward를 누르고 있고(마지막 hold의 임대가 안 끝났고 뒤에 release가 없음)
                          직전 move에서 400 ms 이상 지난 틱. 시점 이동 뒤 400 ms 동안 막힘·진행 감시자가 쉬기 때문이다.
  longest_unjudgeable_s   판정 불가가 이어진 가장 긴 구간(초).
공통: frames, visible_ratio, flicker(1초 미만으로 숨었다가 다시 보인 횟수), detect_ms(p50, p95, max).
불변식: leaf의 max_moves_per_frame이 1을 넘으면 invariant_ok가 false이고 종료 코드 1이다.

AP 측정 창 안에서는 돌리지 않고(12-11까지), 논리 CPU 16-31에 묶은 셸에서 한 번에 하나만 돌린다.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
from PIL import Image

from agent.contracts import Frame, Observation, Status
from agent.harness.recorder import _parse
from agent.perception.minimap_route import RouteObs, RouteParams, detect_route
from agent.perception.signals import thumbnail
from agent.runtime.route_leaves import FollowMinimapRoute
from agent.runtime.route_slm import RouteSlmAgent
from agent.spikes.l3_labels import session_frames
from agent.world.gamecard import CardError, GameCard

MS = 1_000_000
JUDGE_REST_MS = 400
FLICKER_S = 1.0
BLANK_THUMB = np.zeros((18, 32), np.uint8)


@dataclass(frozen=True, eq=False)
class Det:
    """프레임 한 장의 검출 결과. thumb는 막힘 판정이 보는 회색조 썸네일(uint8 18x32)이고, 없으면 변화 없는 검은 화면이다.
    branches는 갈래 후보 각도(카드에 branch_ring_px가 없으면 비어 있다). leaf 팔에 신호 route_branches로 넘긴다."""
    t_ns: int
    frame_id: int
    visible: bool
    angle: float
    thumb: Optional[np.ndarray] = None
    branches: tuple = ()


# ---------------------------------------------------------------- 프레임 읽기·검출

def route_spec(card: GameCard) -> dict:
    spec = card.minimap_route()
    if spec is None:
        raise ValueError('카드에 perception.minimap_route가 없음')
    return spec


def load_detections(session, spec: dict, limit: Optional[int] = None) -> tuple[list[Det], list[float]]:
    """세션 프레임을 시간순으로 읽어 프레임마다 detect_route를 한 번 돌린다. (검출 열, detect_route 시간 ms 열)."""
    _, frames = session_frames(Path(session))
    if limit is not None:
        frames = frames[:limit]
    if not frames:
        raise ValueError(f'{session}: 프레임이 없음')
    roi = tuple(float(v) for v in spec['roi'])
    params = RouteParams.from_spec(spec)
    dets, detect_ms = [], []
    for t_ns, path in frames:
        with Image.open(path) as im:
            rgb = np.asarray(im.convert('RGB'))
        start = time.perf_counter()
        obs = detect_route(rgb, roi, params=params)
        detect_ms.append((time.perf_counter() - start) * 1000.0)
        dets.append(Det(t_ns, _parse(path)[1], bool(obs.visible), float(obs.angle_deg) if obs.visible else 0.0,
                        np.rint(thumbnail(rgb) * 255).astype(np.uint8), tuple(obs.branches)))
    return dets, detect_ms


# ---------------------------------------------------------------- 검출 열 -> 재생·지표

def make_ticks(dets: list[Det], tick_hz: float, obs_lag_ms: float = 0.0) -> list[tuple[int, Det]]:
    """[(틱 시각 ns, 그 틱의 관측 프레임)]. 관측 프레임이 아직 없는 틱(지연 때문에)은 뺀다."""
    if tick_hz <= 0:
        raise ValueError(f'tick_hz는 양수여야 함: {tick_hz}')
    times = [d.t_ns for d in dets]
    period = 1e9 / tick_hz
    lag = int(obs_lag_ms * MS)
    out = []
    for k in range(int((times[-1] - times[0]) / period) + 1):
        t = times[0] + int(round(k * period))
        i = bisect_right(times, t - lag) - 1
        if i >= 0:
            out.append((t, dets[i]))
    return out


def gameplay_state(card: GameCard) -> str:
    for name in card.states():
        if card.state_class(name) == 'gameplay':
            return name
    raise ValueError('카드에 부류가 gameplay인 상태가 없음')


class Recorder:
    """가짜 actuator. 의도를 (틱 시각, 그 틱의 관측 frame_id, intent)로 적고 늘 받아들인다. now는 가상 시계이기도 하다."""

    def __init__(self) -> None:
        self.now = 0
        self.frame_id: Optional[int] = None
        self.log: list[tuple[int, Optional[int], object]] = []

    def __call__(self) -> int:
        return self.now

    def send(self, intent) -> bool:
        self.log.append((self.now, self.frame_id, intent))
        return True

    def release_all(self) -> None:
        pass

    def stopped(self) -> bool:
        return False


def play_leaf(ticks: list[tuple[int, Det]], card: GameCard) -> tuple[list, dict]:
    """FollowMinimapRoute를 루트 트리의 가드처럼 돌린다. (의도 기록, {'jumps', 'switches', 'alt'})."""
    rec = Recorder()
    stats: dict = {}
    snap = {'obs': None}
    ctx = SimpleNamespace(now_ns=0, snap=snap, services={'card': card, 'route_stats': stats}, actuator=rec,
                          emit=lambda src, kind, data: None)
    state = gameplay_state(card)
    ring = bool((card.minimap_route() or {}).get('branch_ring_px'))
    leaf = FollowMinimapRoute()
    running = False
    for t, d in ticks:
        rec.now, rec.frame_id, ctx.now_ns = t, d.frame_id, t
        signals = {'route_visible': d.visible, 'route_bearing': d.angle}
        if ring or d.branches:                          # 지각(make_signals)처럼 카드에 갈래 키가 있으면 늘 낸다
            signals['route_branches'] = list(d.branches)
        snap['obs'] = Observation(d.t_ns, d.frame_id, state, 1.0, signals)
        if d.visible:
            if not running:
                leaf.start(ctx)
                running = True
            if leaf.tick(ctx) is not Status.RUNNING:
                running = False
        elif running:
            leaf.halt(ctx)
            running = False
    return rec.log, {'jumps': stats.get('jumps'), 'switches': stats.get('switches'), 'alt': stats.get('alt')}


class _Source:
    """가짜 FrameSource. 틱마다 시험 루프가 det를 바꿔 끼우고, 검출기는 그 det의 미리 계산한 결과를 돌려준다."""

    def __init__(self) -> None:
        self.det: Optional[Det] = None

    def latest(self) -> Frame:
        thumb = BLANK_THUMB if self.det.thumb is None else self.det.thumb
        return Frame(self.det.frame_id, self.det.t_ns, np.repeat(thumb[..., None], 3, axis=2))

    def route_obs(self, image, roi) -> RouteObs:
        d = self.det
        return RouteObs(arrow=(0.0, 0.0) if d.visible else None, visible=d.visible, angle_deg=d.angle)


def play_slm(ticks: list[tuple[int, Det]], card: GameCard, spec: dict) -> tuple[list, dict]:
    """RouteSlmAgent(advisor 없음)를 틱마다 돌린다. (의도 기록, {'jumps', 'switches', 'stuck_count'})."""
    data = card.data
    if not (((data.get('screen') or {}).get('hud_rois') or {}).get('minimap')):
        data = copy.deepcopy(data)             # route_slm은 screen.hud_rois.minimap을 요구한다. 검출은 spec의 roi로 이미 끝났다
        data.setdefault('screen', {}).setdefault('hud_rois', {})['minimap'] = list(spec['roi'])
    rec, src = Recorder(), _Source()
    agent = RouteSlmAgent(GameCard.from_dict(data, card.base_dir), src, rec, clock=rec, advisor=None,
                          detector=src.route_obs)
    for t, d in ticks:
        rec.now, rec.frame_id, src.det = t, d.frame_id, d
        agent.tick()
    return rec.log, {'jumps': agent.route_jumps, 'switches': None, 'stuck_count': agent.stuck_count}


def judgeable_ticks(log: list, tick_times: list[int], forward_key: str) -> list[bool]:
    """틱마다 판정 가능한가. 그 틱에 보낸 의도를 반영한 뒤의 상태를 본다."""
    by_tick: dict[int, list] = {}
    for t, _, intent in log:
        by_tick.setdefault(t, []).append(intent)
    lease_end: Optional[int] = None       # 마지막 forward hold의 임대 끝(ns). 뗐으면 None
    last_move: Optional[int] = None
    out = []
    for t in tick_times:
        for it in by_tick.get(t, ()):
            if it.kind == 'move' and it.dx:
                last_move = t
            elif it.key == forward_key and it.kind == 'hold':
                lease_end = t + it.ms * MS
            elif it.key == forward_key and it.kind == 'release':
                lease_end = None
        out.append(lease_end is not None and t < lease_end
                   and (last_move is None or t - last_move >= JUDGE_REST_MS * MS))
    return out


def arm_metrics(log: list, extra: dict, tick_times: list[int], forward_key: str, tick_hz: float) -> dict:
    moves = [(fid, it.dx) for _, fid, it in log if it.kind == 'move' and it.dx]
    flips = sum(1 for (_, a), (_, b) in zip(moves, moves[1:]) if (a > 0) != (b > 0))
    per_frame = Counter(fid for fid, _ in moves)
    ok = judgeable_ticks(log, tick_times, forward_key)
    longest = streak = 0
    for good in ok:
        streak = 0 if good else streak + 1
        longest = max(longest, streak)
    return {'moves': len(moves), 'flips': flips, 'max_moves_per_frame': max(per_frame.values(), default=0),
            **extra,
            'judgeable_ratio': round(sum(ok) / len(ok), 4) if ok else 0.0,
            'longest_unjudgeable_s': round(longest / tick_hz, 3)}


def replay(dets: list[Det], card: GameCard, *, tick_hz: float, obs_lag_ms: float = 0.0) -> dict:
    """검출 열 하나를 틱 주기 하나로 두 팔에 재생한다."""
    spec = route_spec(card)
    forward_key = (card.control('forward') or {}).get('key')
    if not forward_key:
        raise ValueError('카드에 controls.forward.key가 없음')
    ticks = make_ticks(dets, tick_hz, obs_lag_ms)
    tick_times = [t for t, _ in ticks]
    return {'tick_hz': tick_hz, 'ticks': len(ticks),
            'leaf': arm_metrics(*play_leaf(ticks, card), tick_times, forward_key, tick_hz),
            'route_slm': arm_metrics(*play_slm(ticks, card, spec), tick_times, forward_key, tick_hz)}


def summarize(dets: list[Det], detect_ms: list[float]) -> dict:
    """검출 열의 공통 지표: frames, visible_ratio, flicker, detect_ms."""
    flicker = 0
    hidden_from: Optional[int] = None
    seen = False
    for d in dets:
        if d.visible:
            if hidden_from is not None and (d.t_ns - hidden_from) < FLICKER_S * 1e9:
                flicker += 1
            hidden_from, seen = None, True
        elif seen and hidden_from is None:
            hidden_from = d.t_ns
    pct = ({'p50': float(np.percentile(detect_ms, 50)), 'p95': float(np.percentile(detect_ms, 95)),
            'max': float(max(detect_ms))} if detect_ms else {'p50': 0.0, 'p95': 0.0, 'max': 0.0})
    return {'frames': len(dets),
            'visible_ratio': round(sum(d.visible for d in dets) / len(dets), 4) if dets else 0.0,
            'flicker': flicker,
            'detect_ms': {k: round(v, 3) for k, v in pct.items()}}


def invariant_ok(runs: list[dict]) -> bool:
    """leaf는 관측 한 장에 한 번만 조향한다."""
    return all(r['leaf']['max_moves_per_frame'] <= 1 for r in runs)


def run(session, card_path, tick_hzs: list[float], obs_lag_ms: float = 0.0, limit: Optional[int] = None) -> dict:
    card = GameCard.load(card_path)
    spec = route_spec(card)
    dets, detect_ms = load_detections(session, spec, limit)
    result = summarize(dets, detect_ms)
    runs = [replay(dets, card, tick_hz=hz, obs_lag_ms=obs_lag_ms) for hz in tick_hzs]
    result.update({'session': str(session), 'card': str(card_path), 'obs_lag_ms': obs_lag_ms, 'runs': runs,
                   'invariant_ok': invariant_ok(runs)})
    return result


# ---------------------------------------------------------------- 명령줄

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='agent.spikes.route_replay', description='미니맵 경로 따라가기 열린 고리 재생')
    ap.add_argument('--session', required=True, help='세션 폴더(frames/, timeline.jsonl)')
    ap.add_argument('--card', required=True, help='gamecard.json(perception.minimap_route가 있어야 한다)')
    ap.add_argument('--tick-hz', type=float, action='append', help='틱 주기(여러 번 줄 수 있다, 기본 10)')
    ap.add_argument('--obs-lag-ms', type=float, default=0.0, help='관측이 틱보다 늦는 ms')
    ap.add_argument('--limit', type=int, help='앞에서부터 이 장수만 읽는다')
    ap.add_argument('--out', help='결과 JSON 파일(없으면 쓰지 않는다)')
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run(args.session, args.card, args.tick_hz or [10.0], args.obs_lag_ms, args.limit)
        if args.out:
            Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    except (ValueError, CardError, OSError) as exc:
        print(f'route_replay: {exc}', file=sys.stderr)
        return 2
    d = result['detect_ms']
    print(f"frames {result['frames']}  visible {result['visible_ratio']:.3f}  flicker {result['flicker']}  "
          f"detect_ms p50 {d['p50']} p95 {d['p95']} max {d['max']}")
    for r in result['runs']:
        for arm in ('leaf', 'route_slm'):
            a = r[arm]
            print(f"tick {r['tick_hz']:g} Hz {arm:9s} moves {a['moves']} flips {a['flips']} "
                  f"max/frame {a['max_moves_per_frame']} jumps {a['jumps']} switches {a['switches']} "
                  + (f"alt {a['alt']} " if 'alt' in a else '') +
                  f"judgeable {a['judgeable_ratio']:.3f} longest_unjudgeable_s {a['longest_unjudgeable_s']}")
    print(f"invariant_ok {result['invariant_ok']}" + (f"  -> {args.out}" if args.out else ''))
    return 0 if result['invariant_ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
