"""화면을 보고 열린 쪽으로만 걷는 탐색 잎(47_M1_탐색_재설계안.md §10).

제자리에서 한 바퀴 둘러보며 깊이 지각(snap['view'])을 지도에 적고, 열려 보이는 칸으로만 걷는다.
벽이 가까우면 닿기 전에 멈추고, 안내 상자가 뜨면 멈춰서 기다린다(문은 과제 트리가 연다).
빠른 지각의 신호(snap['obs'].signals)와 깊이 지각은 다른 스레드가 쓰고, 이 잎은 숫자만 읽는다.
틱 안에서 기다리거나 파일을 읽지 않는다.

벽 앞 멈춤의 근거는 깊이 지각이다. 걷는 중 새 view의 가운데 띠 near_strips개에서 near = 1 − max(띠 값)을 구해,
near가 near_stop 이상인 view가 near_frames장 이어지면 멈춘다. 멈춤에 쓰는 view는 near_max_age_ms 안의 것이어야 한다.
값싼 near_wall 신호(카드의 near_wall() stop·frames)는 view가 살아 있지 않을 때(없거나 view_alive_ms보다 오래됨,
곧 모델을 올리는 첫 15초와 GPU가 없는 환경)에만 쓴다. 문을 보러 가는 hop은 어느 쪽으로도 멈추지 않는다.
녹화 채점(artifacts/cue/cue_eval-20261129-depthstop.json, 접근 구간 166개)에서 벽에 닿기 전에 멈춘 비율은
값싼 near_wall(0.7, 2번 연속)이 0.645, 깊이 정면 값(가운데 띠 2개, 10 Hz, 1번, 문턱 0.8)이 0.928이었다.
깊이로 멈춘 순간의 거리는 중앙값 1.51 m, 10분위 1.00 m였다. 걷는 속도가 4 m/s라 낡은 관측으로는 늦다.
안내 상자 감지는 같은 채점에서 오탐률 0.03 %(37,790장 중 11장, 대부분 실제 상자), 재현율 0.90이다.
안내는 문 2 m 앞(0.5초 거리)에서 뜨므로 prompt_frames 기본값은 1이다.

안내로 기다린 기록은 halt·start를 넘어 남긴다. 같은 (노드, 칸)에서 안내로 기다린 횟수가 prompt_tries에 이르면 다음
안내에는 기다리지 않고 그 칸을 막힘으로 적는다(안 열리는 문·상자 앞에서 과제 트리의 E와 이 잎의 재시작이 끝없이
되풀이되는 것을 끊는다). 안내 대기 중 halt되면 그 시각부터 prompt_cooldown_ms 동안 안내로 멈추지 않는다.
훑기 예산(scan_ms)은 노드에 들어올 때마다 새로 주고, 예산을 넘기면 지도의 skip_scan()으로 훑기를 포기한다
(안 본 칸이 남은 노드를 경로 목표로 삼아 노드 사이를 왕복하지 않게 한다). view가 죽어서 접을 때는 포기하지 않는다.
깊이 모델을 올리는 동안(처음 tick된 뒤 view_wait_ms까지, 아직 view를 한 번도 못 받았을 때)에는 걷지 않고 기다린다.
깊이가 없을 때의 값싼 near_wall 멈춤이 시작 방의 칸을 잘못 막힘으로 적는 것을 피하기 위해서다.
"""
from __future__ import annotations

from typing import Any, Optional

from agent.bt.registry import HOLD_LEASE_MS
from agent.contracts import MAX_MOVE, Intent, Status
from agent.runtime.leaves import _key, look_units
from agent.world.spatial import BLOCKED, OPEN, bearing, sector_of

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

_MS = 1_000_000
_LONG_AGO = -10 ** 18


class ExploreVisual:
    """제자리에서 둘러본 화면으로 열린 쪽을 골라 걷는다. 지도(services['map'])와 자세는 다른 곳이 틱마다 갱신한다.

    틱 순서: 시간 종료 확인, hop 도착 확인, 관측 적기(view·obs), hop 중단 조건(안내·벽·막힘·시간 초과),
    훑기, 고르기, 돌기, 걷기. hop은 고른 목표 하나를 향해 가는 한 구간이다.
    연속 2회 hop 시간 초과면 FAILURE, ms가 지나면 SUCCESS. 벽 앞 멈춤·막힘·안내 끝까지 남음은 실패로 세지 않는다.
    벽 앞 멈춤(깊이 근접 또는 view가 없을 때의 값싼 near_wall)과 안내 대기의 규칙은 모듈 docstring에 있다.
    """

    MAX_FAILS = 2
    WALK_TURN_DEG = 45.0
    """전진 중에 이보다 크게 돌아야 하면 먼저 키를 뗀다."""

    WALK_MARK_MS = 300
    """이 hop에서 이만큼은 걸은 뒤에 노드를 벗어나야 고른 칸을 열림으로 적는다(ExploreUnvisited와 같다)."""

    SCAN_STEPS = 4
    """시야 107.5도에서 한 바퀴를 다 보는 데 드는 장 수(scan 사건의 steps)."""

    DEFAULT_STOP = 0.7
    DEFAULT_FRAMES = 2
    DEFAULT_NEAR_STOP = 0.8
    DEFAULT_NEAR_FRAMES = 1
    DEFAULT_NEAR_STRIPS = 2
    DEFAULT_HFOV = 107.5

    def __init__(self, ms: float = 15000, hop_ms: float = 5000, turn_tol_deg: float = 10,
                 scan_ms: float = 6000, settle_ms: float = 150, view_max_age_ms: float = 500,
                 view_alive_ms: float = 2000, prompt_wait_ms: float = 1500,
                 prompt_cooldown_ms: float = 3000, prompt_frames: int = 1,
                 near_max_age_ms: float = 250, prompt_tries: int = 1, view_wait_ms: float = 20000) -> None:
        self.ms = ms
        self.hop_ms = hop_ms
        self.turn_tol_deg = turn_tol_deg
        self.scan_ms = scan_ms
        self.settle_ms = settle_ms
        self.view_max_age_ms = view_max_age_ms
        self.view_alive_ms = view_alive_ms
        self.prompt_wait_ms = prompt_wait_ms
        self.prompt_cooldown_ms = prompt_cooldown_ms
        self.prompt_frames = prompt_frames
        self.near_max_age_ms = near_max_age_ms
        self.prompt_tries = prompt_tries
        self.view_wait_ms = view_wait_ms
        self._pressed: Optional[str] = None          # 전진 키를 눌러 둔 상태면 그 키
        # halt·start를 넘어 남기는 것
        self._look_ns = _LONG_AGO                    # 이 잎이 마지막으로 시점을 돌린 시각
        self._obs_t = _LONG_AGO                      # 직전에 본 관측의 시각
        self._frame_id: Any = None                   # 직전에 본 view의 frame_id
        self._scan_t0: dict[int, int] = {}           # 노드 id -> 이번 방문에서 처음 훑기 시작한 시각
        self._scan_n: dict[int, int] = {}            # 노드 id -> 이번 방문에서 훑으며 적은 장 수
        self._scan_visit: dict[int, int] = {}        # 노드 id -> 위 두 기록을 만든 방문(Node.visits)
        self._prompt_tries_at: dict[tuple, int] = {}  # (노드 id, 칸) -> 안내로 기다리기 시작한 횟수
        self._prompt_cd_ns = _LONG_AGO               # 이 시각 전에는 안내로 멈추지 않는다
        self._first_tick_ns: Optional[int] = None    # 처음 tick된 시각
        self._view_seen = False                      # view를 한 번이라도 받았다
        self._stop = self.DEFAULT_STOP
        self._frames = self.DEFAULT_FRAMES
        self._depth_stop = self.DEFAULT_NEAR_STOP
        self._depth_frames = self.DEFAULT_NEAR_FRAMES
        self._depth_strips = self.DEFAULT_NEAR_STRIPS
        self._reset(0)

    def _reset(self, now_ns: int) -> None:
        self._t0 = now_ns
        self._hop = None
        self._origin: Optional[int] = None
        self._hop_t0 = 0
        self._walk_t0: Optional[int] = None          # 이 hop에서 처음 전진 키를 누른 시각
        self._hop_fix = 0                            # 이 hop을 고를 때 pose.fix_ns(달라지면 보정이 있었다)
        self._prev_blocked = False
        self._fails = 0
        self._near_n = 0                             # near_wall이 stop 이상인 새 관측이 이어진 수(view가 없을 때만)
        self._depth_n = 0                            # 가운데 띠가 near_stop 이상으로 가까운 새 view가 이어진 수
        self._prompt_n = 0                           # prompt_on인 새 관측이 이어진 수
        self._prompt_since: Optional[int] = None     # 안내로 멈춰 기다리기 시작한 시각
        self._saw_clear = False                      # 기다리는 동안 안내가 없는 새 관측을 봤다
        self._scan_wait = False                      # 훑으려고 돌린 뒤 새 view를 기다린다
        self._door: Optional[tuple[float, float, int]] = None   # 짝이 되는 view를 기다리는 (방위, 폭, 시각)

    def start(self, ctx) -> None:
        self._pressed = None
        self._reset(ctx.now_ns)
        card = ctx.services.get('card')
        near_wall = getattr(card, 'near_wall', None)
        cfg = near_wall() if callable(near_wall) else {}
        self._stop = float(cfg.get('stop', self.DEFAULT_STOP))
        self._frames = int(cfg.get('frames', self.DEFAULT_FRAMES))
        depth = getattr(card, 'depth', None)
        cfg = depth() if callable(depth) else {}
        self._depth_stop = float(cfg.get('near_stop', self.DEFAULT_NEAR_STOP))
        self._depth_frames = int(cfg.get('near_frames', self.DEFAULT_NEAR_FRAMES))
        self._depth_strips = max(1, int(cfg.get('near_strips', self.DEFAULT_NEAR_STRIPS)))

    def tick(self, ctx) -> Status:
        smap, pose, key = ctx.services.get('map'), ctx.snap.get('pose'), _key(ctx, 'forward')
        if smap is None or pose is None or key is None:
            self._release(ctx)
            return FAILURE
        now = ctx.now_ns
        if self._first_tick_ns is None:
            self._first_tick_ns = now
        if (now - self._t0) / 1e6 >= self.ms:
            self._release(ctx)
            return SUCCESS
        if ctx.snap.get('view') is not None:
            self._view_seen = True
        if not self._view_seen and (now - self._first_tick_ns) / 1e6 < self.view_wait_ms and self._view_pending(ctx):
            self._release(ctx)                       # 깊이 모델이 올라오기를 기다린다
            return RUNNING
        blocked = bool(ctx.snap.get('blocked'))
        rising = blocked and not self._prev_blocked
        self._prev_blocked = blocked
        if self._hop is not None and getattr(pose, 'fix_ns', 0) != self._hop_fix:
            self._drop_hop()                         # 보정으로 노드가 바뀐 것은 걸어서 간 것이 아니다: 아무것도 적지 않는다
        if self._hop is not None and self._arrived(smap):
            self._done(smap, now)
        self._observe(ctx, smap, pose)
        if self._hop is not None:
            status = self._check_hop(ctx, smap, rising)
            if status is not None:
                return status
        if self._hop is None:
            status = self._scan(ctx, smap, pose)
            if status is not None:
                return status
            target = self._choose(smap, pose, now)
            if target is None:
                self._release(ctx)
                return FAILURE
            cur = smap.current
            self._hop, self._origin = target, (cur.id if cur is not None else None)
            self._hop_t0, self._prev_blocked, self._walk_t0 = now, blocked, None
            self._hop_fix = getattr(pose, 'fix_ns', 0)
            self._near_n = self._depth_n = self._prompt_n = 0
            ctx.emit('bt', 'explore_target', {'mode': target.mode, 'node': target.node,
                                              'dir': target.dir, 'goal': target.goal})
        if self._hop.mode == 'here':
            want = self._hop.heading
        else:
            nxt = smap.node(self._hop.node)
            if nxt is None:
                return self._fail_hop(ctx, smap)
            want = bearing(pose.x, pose.z, nxt.x, nxt.z)
        err = (want - pose.yaw + 180.0) % 360.0 - 180.0
        if abs(err) > self.turn_tol_deg:
            if self._pressed is not None and abs(err) > self.WALK_TURN_DEG:
                self._release(ctx)
                return RUNNING
            return self._turn(ctx, err)
        if not ctx.actuator.send(Intent('hold', key=key, ms=HOLD_LEASE_MS, tag='forward')):
            self._release(ctx)
            return FAILURE
        self._pressed = key
        if self._walk_t0 is None:
            self._walk_t0 = now
        return RUNNING

    @staticmethod
    def _view_pending(ctx) -> bool:
        """깊이 지각이 올라오는 중인가. 조립하는 쪽이 services['view_pending'](인자 없는 함수)로 알려 준다.
        깊이 지각이 없거나 쓸 수 없게 됐으면 거짓이라 기다리지 않는다(없으면 영영 오지 않을 view를 20초 기다리게 된다)."""
        pending = ctx.services.get('view_pending')
        try:
            return bool(pending()) if callable(pending) else False
        except Exception:
            return False

    def halt(self, ctx) -> None:
        self._release(ctx)
        self._hop = None
        if self._prompt_since is not None:           # 안내를 기다리다 선점됐다: 다시 시작해도 바로 또 멈추지 않는다
            self._prompt_cd_ns = ctx.now_ns + int(self.prompt_cooldown_ms * _MS)
        self._prompt_since = None
        self._scan_wait = False

    # ------------------------------------------------------------ 관측

    def _looked_ns(self, ctx) -> float:
        """마지막으로 시점을 돌린 시각. 이 잎이 돌린 것과 actuator가 아는 것 가운데 늦은 쪽."""
        got = getattr(ctx.actuator, 'last_look_ns', None)
        if isinstance(got, (int, float)) and not isinstance(got, bool):
            return max(self._look_ns, got)
        return self._look_ns

    def _fresh(self, t_ns: float, now_ns: int, looked_ns: float) -> bool:
        """그 시각의 프레임이 마지막 회전보다 settle_ms 뒤이고 view_max_age_ms 안이다."""
        return t_ns > looked_ns + self.settle_ms * _MS and (now_ns - t_ns) / 1e6 <= self.view_max_age_ms

    def _observe(self, ctx, smap, pose) -> None:
        """새것인 obs·view를 받아들인다. 낡은 것은 보기만 하고(다시 보지 않게) 쓰지 않는다."""
        now = ctx.now_ns
        looked = self._looked_ns(ctx)
        alive = self._view_alive(ctx)
        obs = ctx.snap.get('obs')
        t = getattr(obs, 't_ns', None)
        if isinstance(t, (int, float)) and t > self._obs_t:
            self._obs_t = t
            if self._fresh(t, now, looked):
                signals = getattr(obs, 'signals', None) or {}
                self._count(now, signals, alive)
                if signals.get('door_seen'):
                    self._door = (float(signals.get('door_bearing') or 0.0),
                                  float(signals.get('door_width') or 0.0), t)
                else:
                    self._door = None
        view = ctx.snap.get('view')
        if view is None or view.get('frame_id') == self._frame_id:
            return
        self._frame_id = view.get('frame_id')
        strips = view.get('strips')
        t = view.get('t_ns')
        if not strips or not isinstance(t, (int, float)) or not self._fresh(t, now, looked):
            return
        if (now - t) / 1e6 <= self.near_max_age_ms:
            self._count_depth(strips)
        self._apply_view(ctx, smap, pose, strips, float(view.get('hfov_deg') or self.DEFAULT_HFOV))

    def _view_alive(self, ctx) -> bool:
        """마지막 view 프레임이 view_alive_ms 안이다."""
        view = ctx.snap.get('view')
        t = view.get('t_ns') if view is not None else None
        return isinstance(t, (int, float)) and (ctx.now_ns - t) / 1e6 <= self.view_alive_ms

    def _count_depth(self, strips) -> None:
        """새 view의 가운데 띠 near_strips개가 가까우면(near = 1 − 그 띠들의 최댓값 ≥ near_stop) 이은 수를 하나 올린다."""
        start = max(0, len(strips) // 2 - self._depth_strips // 2)
        mid = strips[start:start + self._depth_strips]
        if not mid:
            return
        near = 1.0 - max(mid)
        self._depth_n = self._depth_n + 1 if near >= self._depth_stop else 0

    def _count(self, now_ns: int, signals, view_alive: bool) -> None:
        near = signals.get('near_wall')
        near_hit = (not view_alive) and isinstance(near, (int, float)) and near >= self._stop
        self._near_n = self._near_n + 1 if near_hit else 0
        if signals.get('prompt_on'):
            self._prompt_n = self._prompt_n + 1 if now_ns >= self._prompt_cd_ns else 0
        else:
            self._prompt_n = 0
            self._saw_clear = True

    def _apply_view(self, ctx, smap, pose, strips, hfov: float) -> None:
        node = smap.current
        if node is None:
            return
        now = ctx.now_ns
        door = self._door
        if door is not None and (now - door[2]) / 1e6 > self.view_max_age_ms:
            door = None
        self._visit(node)
        scanning = self._hop is None and smap.needs_scan(now) is not None
        k = sector_of(pose.yaw + door[0]) if door is not None else None
        had_door = node.door[k] if k is not None else False
        smap.observe_view(pose.yaw, strips, hfov, now, door[0] if door is not None else None)
        self._scan_wait = False
        if door is not None and not had_door and node.door[k]:
            ctx.emit('bt', 'door_seen', {'node': node.id, 'bearing': door[0], 'width': door[1]})
        if scanning:
            n = self._scan_n[node.id] = self._scan_n.get(node.id, 0) + 1
            ctx.emit('bt', 'scan', {'node': node.id, 'step': n, 'steps': max(self.SCAN_STEPS, n),
                                    'yaw': pose.yaw})

    # ------------------------------------------------------------ 훑기

    def _visit(self, node) -> None:
        """노드에 새로 들어왔으면(Node.visits가 달라졌으면) 훑기 예산과 장 수를 새로 센다."""
        visits = getattr(node, 'visits', 0)
        if self._scan_visit.get(node.id) != visits:
            self._scan_visit[node.id] = visits
            self._scan_t0.pop(node.id, None)
            self._scan_n.pop(node.id, None)

    def _scan(self, ctx, smap, pose) -> Optional[Status]:
        """지금 노드에 화면으로 안 본 칸이 남았으면 그쪽으로 돌고 새 view를 기다린다. 훑을 일이 없으면 None."""
        now = ctx.now_ns
        node = smap.current
        if not self._view_alive(ctx) or node is None:
            self._scan_wait = False
            return None
        self._visit(node)
        want = smap.needs_scan(now, pose.yaw)
        if want is None:
            return None
        t0 = self._scan_t0.setdefault(node.id, now)
        if (now - t0) / 1e6 >= self.scan_ms:
            skip = getattr(smap, 'skip_scan', None)
            if callable(skip):
                skip()                               # 포기: 안 본 칸을 본 것으로 쳐서 이 노드로 되돌아오지 않게 한다
            self._scan_wait = False
            return None
        self._release(ctx)
        if self._scan_wait:
            return RUNNING
        err = (want - pose.yaw + 180.0) % 360.0 - 180.0
        if abs(err) > self.turn_tol_deg:
            status = self._turn(ctx, err)
            self._scan_wait = status is RUNNING
            return status
        return RUNNING

    def _turn(self, ctx, err: float) -> Status:
        dx = max(-MAX_MOVE, min(MAX_MOVE, look_units(ctx.services.get('card'), err)))
        if not ctx.actuator.send(Intent('move', dx=dx, dy=0, tag='look')):
            self._release(ctx)
            return FAILURE
        self._look_ns = ctx.now_ns
        self._near_n = self._depth_n = self._prompt_n = 0
        self._door = None
        return RUNNING

    # ------------------------------------------------------------ hop

    def _choose(self, smap, pose, now_ns: int):
        """다음 hop의 목표. 물려받는 잎이 고르는 방식을 바꾸는 자리다."""
        return smap.choose(pose, now_ns)

    def _arrived(self, smap) -> bool:
        cur = smap.current
        cur_id = cur.id if cur is not None else None
        if cur_id is None:
            return False
        return cur_id == self._hop.node if self._hop.mode == 'path' else cur_id != self._origin

    def _check_hop(self, ctx, smap, rising: bool) -> Optional[Status]:
        """안내·벽·막힘·시간 초과로 hop을 멈추거나 기다려야 하면 그 틱의 상태를, 아니면 None을 돌려준다."""
        now = ctx.now_ns
        if self._prompt_since is not None:
            if self._saw_clear:
                self._prompt_since = None
                self._prompt_cd_ns = now + int(self.prompt_cooldown_ms * _MS)
                self._hop_t0, self._walk_t0 = now, None
                self._near_n = self._depth_n = self._prompt_n = 0
                return None
            if (now - self._prompt_since) / 1e6 >= self.prompt_wait_ms:
                self._prompt_since = None
                self._prompt_cd_ns = now + int(self.prompt_cooldown_ms * _MS)
                return self._stop_hop(ctx, smap, 'prompt')
            self._release(ctx)
            return RUNNING
        if self._prompt_n >= self.prompt_frames:
            key = (self._origin, self._hop.dir)
            tries = self._prompt_tries_at.get(key, 0)
            if tries >= self.prompt_tries:           # 이 자리에서 이미 기다려 봤다: 또 기다리지 않는다
                self._prompt_cd_ns = now + int(self.prompt_cooldown_ms * _MS)
                return self._stop_hop(ctx, smap, 'prompt')
            self._prompt_tries_at[key] = tries + 1
            self._release(ctx)
            self._prompt_since, self._saw_clear = now, False
            return RUNNING
        near = self._near_n >= self._frames or self._depth_n >= self._depth_frames
        if near and getattr(self._hop, 'why', 'unknown') != 'door':
            return self._stop_hop(ctx, smap, 'near_wall')
        if rising:
            return self._stop_hop(ctx, smap, 'blocked')
        if (now - self._hop_t0) / 1e6 >= self.hop_ms:
            return self._fail_hop(ctx, smap)
        return None

    def _done(self, smap, now_ns: int) -> None:
        if self._walk_t0 is not None and (now_ns - self._walk_t0) / 1e6 >= self.WALK_MARK_MS:
            self._mark(smap, OPEN)
        self._fails = 0
        self._hop = None
        self._prompt_since = None

    def _drop_hop(self) -> None:
        """열림·막힘·실패 횟수·간선 실패를 적지 않고 hop을 버린다. 키는 _done처럼 두고 다음 걸음이 정한다."""
        self._hop = None
        self._prompt_since = None

    def _mark(self, smap, state: str) -> None:
        """지금 노드에서 고른 칸(here)의 결과를 지도에 적는다."""
        if self._hop.mode == 'here' and self._origin is not None:
            smap.set_dir(self._origin, self._hop.dir, state)

    def _block_hop(self, ctx, smap) -> None:
        if self._hop.mode == 'path':
            smap.fail_edge(self._origin, self._hop.node, ctx.now_ns)
        self._mark(smap, BLOCKED)
        self._release(ctx)
        self._hop = None
        self._prompt_since = None

    def _stop_hop(self, ctx, smap, reason: str) -> Status:
        """멈추고 그 칸을 막힘으로 적는다. 실패로 세지 않는다."""
        node = self._origin if self._origin is not None else self._hop.node
        self._block_hop(ctx, smap)
        ctx.emit('bt', 'explore_stop', {'node': node, 'reason': reason})
        return RUNNING

    def _fail_hop(self, ctx, smap) -> Status:
        self._block_hop(ctx, smap)
        self._fails += 1
        return FAILURE if self._fails >= self.MAX_FAILS else RUNNING

    def _release(self, ctx) -> None:
        if self._pressed is not None:
            ctx.actuator.send(Intent('release', key=self._pressed, tag='forward'))
            self._pressed = None
