"""구동기 "경로 + SLM". 이동은 미니맵 GPS 경로를 읽는 코드가 맡고, SLM은 경로 밖 판단만 비동기로 한다.

경로가 보이면 매 틱 경로 각도로 시점을 돌리고 앞으로 걷는다(NAV). SLM은 대화·상호작용·전투·메뉴처럼
화면이 요구하는 때에만 행동을 고르고, 그 행동을 실행하는 동안 NAV를 잠깐 멈춘다. 모델은 제어 경로 밖에 있어
느려도 걸음이 멈추지 않는다. advisor가 None이면 SLM 없이 경로 따라가기만 한다.
"""
from __future__ import annotations

import threading
from collections import deque
from typing import Any, Mapping, Optional

import numpy as np

from agent.contracts import Clock, Emit, FrameSource, Actuator, Intent, default_clock, null_emit
from agent.perception.minimap_route import RouteObs, detect_route
from agent.perception.signals import motion as frame_motion, thumbnail
from agent.runtime.monitors import MOVE_CONTROLS, TrackingActuator
from agent.runtime.slm_only import (KIND, LOOK_LEFT, LOOK_RIGHT, MOTION_OK, WAIT,
                                    action_list, choose_action)

FOLLOW_ROUTE = 'follow_route'
ROUTE_NOTE = ('follow_route means: keep walking along the minimap GPS route (the code steers). '
              'Choose another action only when the screen needs it: a dialogue choice, an interaction prompt, '
              'an enemy, an open menu. ')
TURN_DEADZONE_DEG = 4.0
TURN_GAIN = 0.5
"""남은 각도의 몇 할을 한 틱에 돌리는가. 캡처 지연 동안 같은 보정을 겹쳐 보내 지나치는 것을 줄인다."""
BEHIND_DEG = 150.0
"""이보다 크면 경로가 등 뒤다. +/-180 근처에서 부호가 틀마다 바뀌어 좌우로 흔들리지 않게 직전 회전 방향을 지킨다."""
JUMP_DEG = 45.0
"""직전에 따르던 각도(이번 틱에 돌린 만큼 뺀 예상값 포함)와 이보다 크게 다른 판독은 다른 가지로 본다.
미니맵에 경로와 같은 색의 퀘스트 구역 테두리가 붙으면 탐지기가 두 가지를 틀마다 번갈아 골라
좌우로 떨었다(12-04 실측 134도와 -73도). 튀는 판독은 그 틱에 따르지 않는다."""
SWITCH_N = 4
"""다른 가지가 이만큼 연달아 서로 맞게 나오면 그쪽으로 바꾼다(경로가 정말 바뀐 경우)."""
RESYNC_MS = 1000.0
"""따르던 각도를 이보다 오래 받아들이지 못했으면(경로 안 보임, SLM 행동) 다음 판독을 그대로 받는다."""
FORWARD_MAX_DEG = 60.0
SPRINT_MAX_DEG = 20.0
STUCK_MS = 2500.0
STRAFE_MS = 600
ACTION_PAUSE_MS = 700
HIDDEN_ASK_MS = 500.0
"""경로가 안 보일 때 SLM에 다시 묻는 간격."""
ROUTE_EMIT_MS = 1000.0
LOOK_UNITS = 200
TAP_MS = 80
RECENT = 5
REPEAT_N = 3
REPEAT_WINDOW_MS = 600.0
"""행동 뒤 화면 변화를 보는 창. ACTION_PAUSE_MS보다 짧아야 NAV가 만든 움직임이 섞이지 않는다."""
BLOCK_MS = 10_000.0
NON_REPEAT = (WAIT, FOLLOW_ROUTE, LOOK_LEFT, LOOK_RIGHT) + MOVE_CONTROLS
"""반복 차단을 세지 않는 행동(이동류와 아무것도 하지 않는 행동)."""


def _ns(ms: float) -> int:
    return int(ms * 1e6)


def _diff(a: float, b: float) -> float:
    """두 각도의 차(0~180). +/-180 근처의 부호 바뀜은 차이로 보지 않는다."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


class RouteSlmAgent:
    def __init__(self, card, source: FrameSource, actuator: Actuator, *,
                 clock: Clock = default_clock, emit: Emit = null_emit, advisor: Any = None,
                 hz: float = 10.0, objective: str = '',
                 extra_controls: Optional[Mapping[str, str]] = None,
                 detector=detect_route, units_per_deg: float = 20.0, max_turn_units: int = 600,
                 ask_every_ms: float = 2000, hold_ms: int = 300) -> None:
        self.card = card
        self.source = source
        self.clock = clock
        self.emit = emit
        self.advisor = advisor
        self.hz = hz
        self.objective = objective
        self.detector = detector
        self.units_per_deg = units_per_deg
        self.max_turn_units = max_turn_units
        self.ask_every_ms = ask_every_ms
        self.hold_ms = hold_ms
        self.actuator = TrackingActuator(actuator, emit, clock)
        self.forbidden_entered = False            # 화면 상태를 판정하지 않는다
        self.extra_controls = dict(extra_controls or {})
        self.base_actions = action_list(card, self.extra_controls)
        screen = card.data.get('screen') or {}
        self.roi = (screen.get('hud_rois') or {}).get('minimap')
        if not (isinstance(self.roi, (list, tuple)) and len(self.roi) == 4
                and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in self.roi)):
            raise ValueError(f'route_slm needs screen.hud_rois.minimap (x0, y0, x1, y1 ratios): {self.roi!r}')
        if FOLLOW_ROUTE in self.extra_controls:
            raise ValueError(f'extra control name already used: {FOLLOW_ROUTE}')
        self.ticks = 0
        self.errors = 0
        self.rejected = 0
        self.nav_ticks = 0
        self.stuck_count = 0
        self.blocked_count = 0
        self.slm_results = 0
        self.slm_actions: dict[str, int] = {}
        self.model_ms: list[float] = []
        self._obs_ticks = 0
        self._visible_ticks = 0
        self._last_tick_ns: Optional[int] = None
        self._prev_thumb: Optional[np.ndarray] = None
        self._turn_sign = 0                       # 직전 회전 방향(+1 오른쪽, -1 왼쪽)
        self._track_deg: Optional[float] = None   # 따르는 가지의 각도(이번 틱에 돌린 만큼 뺀 예상값)
        self._track_prev: Optional[float] = None  # 그 직전 판독(캡처 지연으로 돌린 것이 아직 안 보일 때)
        self._track_ns = -10**18                  # 따르는 가지를 마지막으로 받아들인 시각
        self._cand: list[float] = []              # 따르는 가지와 다른 판독이 연달아 나온 것
        self.route_jumps = 0
        self._pause_until_ns = -10**18            # SLM 행동·끼임 풀기 동안 NAV를 멈추는 기한
        self._fwd_since_ns: Optional[int] = None  # forward를 이어서 누르기 시작한 시각
        self._last_motion_ns = -10**18            # 화면 움직임이 MOTION_OK 이상이던 마지막 시각
        self._last_route_emit_ns = -10**18
        self._last_req_ns: Optional[int] = None
        self._last_req_visible = False
        self._recent: deque[str] = deque(maxlen=RECENT)
        self._moved_since_action = False
        self._blocked: dict[str, int] = {}        # 행동 -> 차단 끝 시각(ns)
        self._streak_action: Optional[str] = None
        self._streak: list[dict] = []             # 같은 행동의 최근 실행: {'until': ns, 'moved': bool}

    # ------------------------------------------------------------ 한 틱

    def tick(self) -> None:
        if self.actuator.stopped():
            return
        frame = self.source.latest()
        if frame is None:
            return
        now = self.clock()
        thumb = thumbnail(frame.image)
        value = frame_motion(self._prev_thumb, thumb)
        self._prev_thumb = thumb
        if value > MOTION_OK:
            self._last_motion_ns = now
            if now < self._pause_until_ns:        # NAV가 멈춘 동안의 움직임만 행동의 결과로 본다
                self._moved_since_action = True
        obs = self.detector(frame.image, self.roi)
        self._obs_ticks += 1
        if obs.visible:
            self._visible_ticks += 1
        self._emit_route(obs, now)
        self._update_streak(value, now)
        if self.advisor is not None:
            self._handle_result(now)
            self._maybe_ask(frame, obs, now)
        if now >= self._pause_until_ns and obs.visible:
            self._nav(obs, now)
        else:
            if now >= self._pause_until_ns:       # 경로가 안 보인다. 멈춰 선다
                self._release_nav()
            self._fwd_since_ns = None
        end = self.clock()
        dt_ms = (now - self._last_tick_ns) / 1e6 if self._last_tick_ns is not None else 0.0
        self.emit('runtime', 'tick_stats', {
            'dt_ms': dt_ms, 'tick_ms': (end - now) / 1e6, 'frame_age_ms': frame.age_ms(now)})
        self._last_tick_ns = now
        self.ticks += 1

    def _emit_route(self, obs: RouteObs, now: int) -> None:
        if (now - self._last_route_emit_ns) / 1e6 >= ROUTE_EMIT_MS:
            self._last_route_emit_ns = now
            self.emit('runtime', 'route', {'visible': bool(obs.visible), 'angle': float(obs.angle_deg),
                                           'dist_px': float(obs.dist_px)})

    # ------------------------------------------------------------ 이동(NAV)

    def _key(self, name: str) -> Optional[str]:
        control = self.card.control(name)
        return control.get('key') if control else None

    def _release_nav(self) -> None:
        for name in ('forward', 'sprint'):
            key = self._key(name)
            if key:
                self.actuator.send(Intent('release', key))

    def _accept(self, angle: float, now: int) -> bool:
        """이번 판독을 따르는가. 따르던 가지와 맞거나, 다른 가지가 SWITCH_N번 연달아 서로 맞게 나왔으면 True."""
        fresh = self._track_deg is None or (now - self._track_ns) / 1e6 > RESYNC_MS
        near = fresh or any(_diff(angle, ref) <= JUMP_DEG
                            for ref in (self._track_deg, self._track_prev) if ref is not None)
        if not near:
            self.route_jumps += 1
            if self._cand and _diff(angle, self._cand[-1]) > JUMP_DEG:
                self._cand = []
            self._cand.append(angle)
            if len(self._cand) < SWITCH_N:
                return False
        self._cand = []
        self._track_prev = angle
        self._track_ns = now
        return True

    def _nav(self, obs: RouteObs, now: int) -> None:
        angle = obs.angle_deg
        if not self._accept(angle, now):
            return                                # 튀는 판독: 이번 틱은 돌지도 걷기를 바꾸지도 않는다
        self.nav_ticks += 1
        if abs(angle) > BEHIND_DEG and self._turn_sign:
            angle = self._turn_sign * abs(angle)
        if abs(angle) > TURN_DEADZONE_DEG:
            dx = max(-self.max_turn_units, min(self.max_turn_units, round(angle * self.units_per_deg * TURN_GAIN)))
            self._turn_sign = 1 if dx > 0 else -1
            self.actuator.send(Intent('move', dx=int(dx)))
            self._track_deg = angle - dx / self.units_per_deg
        else:
            self._track_deg = angle
        forward = self._key('forward')
        if abs(angle) < FORWARD_MAX_DEG:
            if forward:
                self.actuator.send(Intent('hold', forward, ms=self.hold_ms))
                if self._fwd_since_ns is None:
                    self._fwd_since_ns = now
        else:
            if forward:
                self.actuator.send(Intent('release', forward))
            self._fwd_since_ns = None
        sprint = self._key('sprint')
        if sprint:
            if abs(angle) < SPRINT_MAX_DEG:
                self.actuator.send(Intent('hold', sprint, ms=self.hold_ms))
            else:
                self.actuator.send(Intent('release', sprint))
        self._check_stuck(angle, now)

    def _check_stuck(self, angle: float, now: int) -> None:
        """forward를 오래 누르는데 화면이 계속 안 변하면 뛰어넘고 옆으로 비킨다."""
        if self._fwd_since_ns is None:
            return
        still_ms = (now - max(self._fwd_since_ns, self._last_motion_ns)) / 1e6
        if still_ms <= STUCK_MS:
            return
        self.stuck_count += 1
        jump = self.card.control('jump')
        if jump and jump.get('key'):
            self.actuator.send(Intent('tap', jump['key'], ms=int(jump.get('ms', TAP_MS))))
        side = self._key(('left', 'right')[(self.stuck_count - 1) % 2])
        if side:
            self.actuator.send(Intent('hold', side, ms=STRAFE_MS))
        self._pause_until_ns = now + _ns(STRAFE_MS)
        self._fwd_since_ns = None
        self.emit('runtime', 'route_stuck', {'count': self.stuck_count, 'still_ms': still_ms,
                                             'angle': float(angle)})

    # ------------------------------------------------------------ SLM

    def _blocked_names(self, now: int) -> list[str]:
        for name in [n for n, until in self._blocked.items() if until <= now]:
            del self._blocked[name]
        return [a for a in self.base_actions if a in self._blocked]

    def _maybe_ask(self, frame, obs: RouteObs, now: int) -> None:
        if self.advisor.busy():
            return
        gap = self.ask_every_ms if self._last_req_visible else HIDDEN_ASK_MS
        if self._last_req_ns is not None and (now - self._last_req_ns) / 1e6 < gap:
            return
        blocked = self._blocked_names(now)
        actions = ([FOLLOW_ROUTE] if obs.visible else []) + [a for a in self.base_actions if a not in blocked]
        system, _, schema, validate = choose_action(actions, self.objective)
        head, sep, tail = system.partition('Answer with JSON only.')
        system = head + ROUTE_NOTE + sep + tail
        route = f'visible, angle {obs.angle_deg:+.0f} deg (positive = right)' if obs.visible else 'not visible'
        text = ('Situation. '
                f'Minimap route: {route}. '
                f'Recent actions (oldest first): {", ".join(self._recent) if self._recent else "none"}. '
                f'Screen changed since the last action: {"yes" if self._moved_since_action else "no"}. '
                f'Blocked actions: {", ".join(blocked) if blocked else "none"}. '
                'Choose the next action.')
        self._last_req_ns = now
        self._last_req_visible = bool(obs.visible)
        self.advisor.request(KIND, system, text, schema, 0, image=frame.image, validate=validate)

    def _handle_result(self, now: int) -> None:
        result = self.advisor.poll()
        if result is None:
            return
        self.slm_results += 1
        self.model_ms.append(float(result.ms))
        if not result.ok or not isinstance(result.data, dict):
            self.rejected += 1
            return
        action = result.data.get('action')
        if not isinstance(action, str):
            self.rejected += 1
            return
        if action in self._blocked_names(now):
            return                                # 차단 중인 행동은 무시하고 NAV를 계속한다
        self.slm_actions[action] = self.slm_actions.get(action, 0) + 1
        self._recent.append(action)
        self._moved_since_action = False
        self.emit('runtime', 'route_action', {'action': action, 'ms': float(result.ms)})
        self._act(action, now)

    def _act(self, action: str, now: int) -> None:
        if action in (WAIT, FOLLOW_ROUTE):
            return
        if action in (LOOK_LEFT, LOOK_RIGHT):
            dx = -LOOK_UNITS if action == LOOK_LEFT else LOOK_UNITS
            self.actuator.send(Intent('move', dx=dx))
            return
        self._release_nav()
        self._fwd_since_ns = None
        self._pause_until_ns = now + _ns(ACTION_PAUSE_MS)
        if action in self.extra_controls:
            self.actuator.send(Intent('tap', self.extra_controls[action], ms=TAP_MS))
        else:
            control = self.card.control(action) or {}
            key = control.get('key')
            if not key:
                return
            ms = self.hold_ms if action in MOVE_CONTROLS else int(control.get('ms', TAP_MS))
            self.actuator.send(Intent('tap', key, ms=ms))
        if action not in NON_REPEAT:
            self._track_repeat(action, now)

    # ------------------------------------------------------------ 반복 차단

    def _track_repeat(self, action: str, now: int) -> None:
        if self._streak_action != action:
            self._streak_action = action
            self._streak = []
        self._streak.append({'until': now + _ns(REPEAT_WINDOW_MS), 'moved': False})
        del self._streak[:-REPEAT_N]

    def _update_streak(self, value: float, now: int) -> None:
        """같은 행동이 연달아 REPEAT_N번 실행됐고 매번 1초 안에 화면이 안 변했으면 그 행동을 막는다."""
        if not self._streak:
            return
        if value > MOTION_OK:
            for rec in self._streak:
                if now <= rec['until']:
                    rec['moved'] = True
        if (len(self._streak) == REPEAT_N
                and all(rec['until'] <= now and not rec['moved'] for rec in self._streak)):
            action = self._streak_action
            self._blocked[action] = now + _ns(BLOCK_MS)
            self.blocked_count += 1
            self._streak, self._streak_action = [], None
            self.emit('runtime', 'action_blocked', {'action': action, 'ms': BLOCK_MS, 'repeats': REPEAT_N})

    # ------------------------------------------------------------ 실행

    def _safe_tick(self) -> None:
        try:
            self.tick()
        except Exception:                          # noqa: BLE001  틱 하나가 틀려도 run은 이어 간다
            self.errors += 1
            self.actuator.release_all()

    def run(self, stop: threading.Event, seconds: Optional[float] = None) -> None:
        """hz를 상한으로 틱을 돈다. 끝날 때 전부 뗀다. advisor는 세션이 멈춘다."""
        period_ns = int(1e9 / self.hz)
        t_end = self.clock() + int(seconds * 1e9) if seconds is not None else None
        try:
            next_ns = self.clock()
            while not stop.is_set():
                if t_end is not None and self.clock() >= t_end:
                    break
                self._safe_tick()
                next_ns += period_ns
                wait = (next_ns - self.clock()) / 1e9
                if wait > 0:
                    stop.wait(wait)
                else:
                    next_ns = self.clock()        # 밀렸으면 따라잡으려 하지 않는다
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        self.actuator.release_all()

    def report(self) -> dict:
        if self.model_ms:
            p50, p95 = (float(np.percentile(self.model_ms, q)) for q in (50, 95))
        else:
            p50 = p95 = 0.0
        return {
            'driver': 'route_slm',
            'ticks': self.ticks,
            'model_ms_p50': p50,
            'model_ms_p95': p95,
            'rejected': self.rejected,
            'errors': self.errors,
            'extra_controls': dict(self.extra_controls),
            'objective': self.objective,
            'intents_sent': self.actuator.sent,
            'intents_refused': self.actuator.refused,
            'forbidden_entered': self.forbidden_entered,
            'tree_errors': 0,
            'monitor_errors': 0,
            'probe': None,
            'perception': None,
            'route_visible_ratio': self._visible_ticks / self._obs_ticks if self._obs_ticks else 0.0,
            'nav_ticks': self.nav_ticks,
            'route_jumps': self.route_jumps,
            'stuck_count': self.stuck_count,
            'blocked_count': self.blocked_count,
            'slm_actions': dict(self.slm_actions),
            'slm_results': self.slm_results,
        }
