"""화면 안 퀘스트 마커 쪽으로 걷는 BT 잎 steer_to_marker.

지각이 내는 신호(snap['obs'].signals의 marker_seen, marker_bearing)를 읽는다. 경로(follow_minimap_route)가 안 보일 때
쓰는 대체 길잡이다. 카드에 mission.marker 절이나 perception.quest_marker 절이 없으면 FAILURE다.

새 관측(frame_id가 바뀐 것)만 본다. 마커가 안 보이면 전진 키를 떼고 RUNNING이다(끊는 것은 바깥 가드/Timeout).
|bearing| > align_deg면 전진 키를 떼고 시점을 한 번 돌린다(새 관측당 최대 한 번, 돌린 각 = bearing * turn_gain).
|bearing| <= align_deg면 전진 키를 forward_ms 동안 누른 상태로 둔다(새 정렬 관측이 오면 그때부터 다시 센다).
halt면 누른 키를 모두 뗀다.

경로가 안 보인 지 오래됐나(route_hidden, 감시자 RouteHidden): mission_marker 가드가 쓴다. 감시자가 게임 화면에서 경로(route_visible)가
안 보이기 시작한 관측 시각을 bb['route_hidden_since_ns']에 쓰고(보이거나 게임 화면이 아니면 None), 조건은 지금 관측도 안 보이고
ROUTE_HIDDEN_MS 넘게 이어졌을 때 참이다. 12-05 Head(B): 37차 20261205-160311 은신 목숨에서 route_visible이 한 관측만 거짓이 돼도
마커 가지가 경로 잎을 끊고 가장자리 마커 쪽으로 −72도를 한 번에 돌았다(우회 회전 도중 흐린 프레임 등). 저장 프레임 재생(열린 고리,
런타임과 같은 신호): 가드 진입 37차 22 → 15·시점 회전(30도 넘음) 6 → 3, 36차 24 → 16·8 → 6. 남는 것은 경로가 실제로 1초 넘게
안 보인 구간이고, 서서 걸은 목숨의 마커 걷기(경로 없는 구간)는 최대 1초 늦게 그대로 시작한다.
"""
from __future__ import annotations

import math
from numbers import Real
from typing import Optional

from agent.bt.registry import HOLD_LEASE_MS, Registry
from agent.contracts import Intent, Status
from agent.runtime.leaves import _key, _send_look, look_units

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

DEFAULT_ALIGN_DEG = 30.0
DEFAULT_TURN_GAIN = 0.8
DEFAULT_FORWARD_MS = 700
LOOK_SETTLE_MS = 100
"""시점 이동 뒤 이만큼 안에 찍힌 프레임은 아직 돌기 전 화면일 수 있어 돌기 판단에 쓰지 않는다(입력 → 화면 지연)."""
ROUTE_HIDDEN_MS = 1000
"""경로가 이만큼 이어서 안 보여야 마커 가지가 경로 잎을 끊는다(모듈 설명)."""


def _ns(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


class RouteHidden:
    """감시자. 게임 화면에서 경로가 안 보이기 시작한 관측 시각을 bb['route_hidden_since_ns']에 쓴다(모듈 설명)."""

    def update(self, snap, now_ns: int, bb) -> None:
        obs = snap.get('obs')
        signals = getattr(obs, 'signals', None)
        since = bb.get('route_hidden_since_ns')
        if (not isinstance(signals, dict) or signals.get('route_visible') is True
                or getattr(snap.get('belief'), 'state_class', None) != 'gameplay'):
            since = None
        elif not _ns(since):
            t_ns = getattr(obs, 't_ns', None)
            since = min(t_ns, now_ns) if _ns(t_ns) else now_ns
        bb.set('route_hidden_since_ns', since)


def route_hidden(ctx) -> bool:
    """지금 관측에서 경로가 안 보이고, 안 보인 지 ROUTE_HIDDEN_MS가 지났다."""
    signals = getattr(ctx.snap.get('obs'), 'signals', None)
    if not isinstance(signals, dict) or signals.get('route_visible') is True:
        return False
    since = ctx.snap.get('route_hidden_since_ns')
    return _ns(since) and (ctx.now_ns - since) / 1e6 >= ROUTE_HIDDEN_MS


class SteerToMarker:
    """마커 쪽으로 돌고 걷는다. 지속형이라 스스로 끝나지 않는다(RUNNING). 입력 보내기가 거절되면 키를 떼고 FAILURE."""

    def __init__(self) -> None:
        self._cfg: Optional[dict] = None
        self._forward: Optional[str] = None
        self._last_frame_id: Optional[int] = None
        self._walk_until_ns: Optional[int] = None      # 이 시각까지 전진 키를 누른다
        self._pressed = False                          # 누른 키가 있을 수 있다(release할 때만 지운다)

    def start(self, ctx) -> None:
        card = ctx.services.get('card')
        mission = card.mission() if card is not None else None
        marker = (mission or {}).get('marker')
        self._cfg = None
        if marker is not None and card.quest_marker() is not None:
            self._cfg = {
                'align_deg': float(marker.get('align_deg', DEFAULT_ALIGN_DEG)),
                'turn_gain': float(marker.get('turn_gain', DEFAULT_TURN_GAIN)),
                'forward_ms': float(marker.get('forward_ms', DEFAULT_FORWARD_MS)),
            }
        self._forward = _key(ctx, 'forward')
        self._last_frame_id = None
        self._walk_until_ns = None
        self._pressed = False

    def tick(self, ctx) -> Status:
        if self._cfg is None or self._forward is None:
            return FAILURE
        obs = ctx.snap.get('obs')
        if obs is not None and obs.frame_id != self._last_frame_id:
            self._last_frame_id = obs.frame_id
            if self._before_last_look(ctx, obs):
                return self._renew(ctx)          # 돌기 전(또는 막 돈) 화면이다. 그 bearing으로 또 돌면 두 번 돈다
            return self._on_new_obs(ctx, getattr(obs, 'signals', None) or {})
        return self._renew(ctx)

    @staticmethod
    def _before_last_look(ctx, obs) -> bool:
        """관측 프레임이 마지막 시점 이동 + LOOK_SETTLE_MS보다 앞이다. 마지막 시점 이동 시각을 모르면 거짓."""
        looked = getattr(ctx.actuator, 'last_look_ns', None)
        t_ns = getattr(obs, 't_ns', None)
        if not isinstance(looked, (int, float)) or not isinstance(t_ns, (int, float)):
            return False
        return t_ns <= looked + LOOK_SETTLE_MS * 1_000_000

    def halt(self, ctx) -> None:
        self._release(ctx)
        self._walk_until_ns = None

    def _on_new_obs(self, ctx, signals) -> Status:
        bearing = signals.get('marker_bearing')
        if (not signals.get('marker_seen') or isinstance(bearing, bool) or not isinstance(bearing, Real)
                or not math.isfinite(bearing)):
            self._stop(ctx)
            return RUNNING
        if abs(bearing) > self._cfg['align_deg']:
            self._stop(ctx)
            dx = look_units(ctx.services['card'], bearing * self._cfg['turn_gain'])
            if not _send_look(ctx, dx):
                return FAILURE
            return RUNNING
        self._walk_until_ns = ctx.now_ns + int(self._cfg['forward_ms'] * 1_000_000)
        return self._renew(ctx)

    def _renew(self, ctx) -> Status:
        """걷는 중이면 남은 시간 이하의 짧은 기한으로 hold를 다시 보낸다. 시간이 다 됐으면 뗀다."""
        if self._walk_until_ns is None:
            return RUNNING
        remaining_ms = (self._walk_until_ns - ctx.now_ns) / 1e6
        if remaining_ms <= 0:
            self._stop(ctx)
            return RUNNING
        self._pressed = True
        lease = max(1, min(HOLD_LEASE_MS, int(remaining_ms)))
        if not ctx.actuator.send(Intent('hold', key=self._forward, ms=lease, tag='forward')):
            self._stop(ctx)
            return FAILURE
        return RUNNING

    def _stop(self, ctx) -> None:
        """걷기를 멈춘다. 누른 키가 있을 수 있으면 뗀다."""
        self._walk_until_ns = None
        if self._pressed:
            self._release(ctx)

    def _release(self, ctx) -> None:
        if self._forward is not None:
            ctx.actuator.send(Intent('release', key=self._forward, tag='forward'))
        self._pressed = False


def register_marker_leaves(registry: Registry) -> None:
    registry.register_action('steer_to_marker', SteerToMarker)
    registry.register_condition('route_hidden', route_hidden)
