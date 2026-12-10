"""에이전트 조립 지점. 지각 → 믿음 → 감시자 → BT 틱을 한 바퀴로 묶는다.

틱은 모델·디스크·네트워크를 기다리지 않는다(불변식 I1). 느린 일은 SLM 조언자 스레드와
기록 스레드가 한다. 이 파일만 모든 패키지를 안다.
"""
from __future__ import annotations

from collections import deque
import dataclasses
import math
import os
import threading
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from agent.bt import BehaviorTree, TickContext, default_registry, load_tree, validate_tree
from agent.contracts import (
    Actuator, Blackboard, Clock, Emit, FrameSource, Observation, Status, default_clock, null_emit,
)
from agent.perception.classifier import build_classifier
from agent.perception.fast import FastPerception
from agent.runtime import trees
from agent.perception.ocr import OcrUnavailable, TesseractOcr
from agent.perception import registry as registry_signals
from agent.perception.slow import SlowPerception
from agent.plugins import PluginRegistry, default_plugin_registry
from agent.runtime.leaves import register_runtime_leaves
from agent.runtime.servo_leaves import register_servo_leaves
from agent.runtime.subgoal_leaves import SubgoalMonitor, register_subgoal_leaves, subgoal_enabled
from agent.runtime.topo_leaves import TopoMonitor, register_topo_leaves
from agent.world.topo_nav import TopoConfig
from agent.runtime.skills import register_skill_leaves
from agent.runtime.landmark_leaves import register_landmark_leaves
from agent.runtime.route_leaves import register_route_leaves
from agent.runtime.mission_combat import register_combat_leaves
from agent.runtime.mission_skill import register_combat_skill_leaves
from agent.runtime.threat_leaves import register_threat_leaves
from agent.runtime.mission_dist import DistBias, dist_bias_enabled, register_dist_leaves
from agent.runtime.mission_heading import LoopHeading, loop_heading_enabled
from agent.runtime.mission_input import input_feed
from agent.runtime.mission_leaves import register_mission_leaves
from agent.runtime.mission_steer import RouteHidden, register_marker_leaves
from agent.runtime.mission_upper import UpperEscape, register_upper_leaves, upper_escape_enabled
from agent.runtime.mission_monitor import MissionMonitor
from agent.runtime.mission_breakaway import DeathStreak, death_streak_enabled
from agent.runtime.mission_stealth import StealthFilter, StealthMode, blocked_keys, stealth_enabled
from agent.runtime.mission_damage import DamageReflex, damage_reflex_enabled
from agent.runtime.mission_talk import TalkHold, talk_hold_enabled
from agent.runtime.mission_trees import mission_library
from agent.runtime.monitors import (
    BumpMonitor, LandmarkMonitor, MapMonitor, ProgressMonitor, RecoveryMonitor, SlmBridge, StuckMonitor,
    TrackingActuator,
)
from agent.world.model import BeliefUpdater, ExpectationTracker, WorldModel
from agent.world.landmarks import LandmarkMemory
from agent.world.loopclose import LoopCloser, LoopConfig
from agent.world.odometry import Odometry
from agent.world.spatial import SpatialMap
from agent.world.local_costmap import LocalCostmap2D
from agent.world.threat_tracker import MultiThreatTracker
from agent.control.channel_controller import ChannelController

BLIND_AGE_MS = 1e9
"""프레임이 한 장도 없을 때의 프레임 나이."""
BLIND_REPORT_MS = 60_000.0
"""tick_stats에 적는 프레임 나이의 상한. 눈먼 틱이 지표의 분위수를 터뜨리지 않게 한다."""


class SubtreeCache:
    """이름으로 서브트리 노드를 꺼낸다. 처음 쓸 때 검증하고 적재한다."""

    def __init__(self, registry, library: Mapping[str, dict]) -> None:
        self._registry = registry
        self._library = library
        self._nodes: dict[str, Any] = {}

    def ok(self, name: str) -> bool:
        if name not in self._library:
            return False
        spec = {'type': 'Timeout', 'ms': trees.PLAN_TIMEOUT_MS, 'child': {'type': 'Subtree', 'ref': name}}
        return not validate_tree(spec, self._registry, self._library)

    def get(self, name: str):
        if name not in self._nodes:
            if not self.ok(name):
                return None
            # ok()가 검증한 것과 같은 모양(Timeout 아래)으로 적재한다
            spec = {'type': 'Timeout', 'ms': trees.PLAN_TIMEOUT_MS, 'child': {'type': 'Subtree', 'ref': name}}
            self._nodes[name] = load_tree(spec, self._registry, self._library)
        return self._nodes[name]

MAP_RADIUS_M = 5.0
"""지도 노드의 반경. 2 m로 하면 12 m 방 하나에 노드가 수십 개 생겨 방 안만 훑는다(실측: 3분에 방 3개)."""
MAP_TRUST_MS = 120_000
"""이보다 오래 확인하지 못한 노드는 위치를 믿지 않는다. 실측(아레나, 과제와 SLM을 켠 7분 실행 2회):
추정 위치의 오차 중앙값이 60초 구간에서 3.4~6.0 m, 120초 구간에서 4.5~8.0 m로 노드 반경과 비슷해진다."""

class Agent:
    def __init__(self, card, source: FrameSource, actuator: Actuator, *,
                 clock: Clock = default_clock, emit: Emit = null_emit,
                 classifier: Any = None, advisor: Any = None, probe: bool = True,
                 extra_library: Optional[Mapping[str, dict]] = None,
                 task_subtrees: Optional[Mapping[str, str]] = None,
                 extra_signals: Optional[list[Callable]] = None,
                 register: Optional[Callable] = None,
                 hz: float = 10.0, inline_perception: bool = False, seed: int = 0,
                 world_model: bool = True, goal: Optional[Mapping[str, Any]] = None,
                 ocr: Any = None, depth: Any = None, place: Any = None, marker_ocr: Any = None,
                 prior: Optional[Mapping[str, Any]] = None, strategy: Any = None,
                 plugin_registry: Optional[PluginRegistry] = None,
                 subgoal: Optional[bool] = None, subgoal_advisor: Any = None,
                 vision_bus: Any = None) -> None:
        """depth: 화면 탐색(map.explorer가 visual)이거나 월드모델을 켜고 카드에 perception.depth 절이 있을 때의 깊이 지각. None이면 카드로 스스로 만들고,
        False면 만들지 않고, 객체면 그것을 쓴다(start·stop·stats·available을 가진 것). 그 밖의 구성에서는 쓰지 않는다.
        place: 돌아온 곳 확인(map.loop)을 켠 카드일 때의 장소 지각. depth와 같은 규약이고,
        지도나 map.loop가 없으면 객체를 받아도 쓰지 않는다.
        strategy: 사망 뒤 전략 전환(mission_strategy.StrategyRunner). 감시자 맨 뒤에서 부르고 services['card']를 바꿀 수 있다.
        prior: prior.load가 돌려준 지난 실행의 표지 문서. 표지 기억이 만들어졌을 때만, 카드에 있는 종류만 미리 채운다."""
        self.card = card
        self.clock = clock
        self.emit = emit
        self.hz = hz
        self.inline_perception = inline_perception
        self.bb = Blackboard({'mode': 'progress', 'stuck': False, 'blocked': False, 'plan': None, 'pose': None,
                              'forbidden': False,
                              'goal': dict(goal) if goal else None, 'goal_done': None,
                              'text': {}, 'target': None,
                              'objective': None, 'probe': None, 'frame_age_ms': BLIND_AGE_MS})
        self.forbidden_entered = False
        self.monitor_errors = 0
        self.last_monitor_error: Optional[str] = None
        self.source = source
        self.actuator = TrackingActuator(actuator, emit, clock)

        self.world_model = world_model
        if world_model:
            self.world = WorldModel(card, emit)
            confirm = 3
        else:
            # 비교군(월드모델 끔): 전이 그래프가 없고 기대를 세우지 않는다. 믿음은 그때그때의 관측 그대로다
            bare = dict(card.data)
            bare['transitions'] = []
            self.world = WorldModel(type(card).from_dict(bare, getattr(card, 'base_dir', None)), emit)
            confirm = 1
        # 규칙 분류기는 "다른 규칙이 다 틀렸을 때의 기본 상태"를 신뢰도 0.5로 준다. 그것도 믿어야 한다.
        self.beliefs = BeliefUpdater(card, clock, emit, confirm_frames=confirm, min_confidence=0.5)
        self.expect = ExpectationTracker(self.world, emit)

        registry = default_registry()
        register_runtime_leaves(registry)
        register_skill_leaves(registry)
        register_landmark_leaves(registry)         # 표지를 쓰지 않는 구성에서는 조건이 거짓이라 그 가지가 돌지 않는다
        register_route_leaves(registry)
        register_mission_leaves(registry)          # 카드에 mission 절이 없으면 조건이 거짓, 행동이 FAILURE다
        register_marker_leaves(registry)
        register_upper_leaves(registry)
        register_combat_leaves(registry)           # 카드에 mission.combat·perception.enemy_marker·perception.combat가 없으면 꺼진다
        register_combat_skill_leaves(registry)     # 카드에 mission.skill이 없으면 꺼진다
        register_threat_leaves(registry)           # 카드에 mission.threat이 꺼져 있으면(기본) 조건이 거짓
        register_dist_leaves(registry)
        register_topo_leaves(registry)             # 범용 시각 위상 프론티어 탐색
        register_servo_leaves(registry)            # 범용 고주파 위협 서보
        register_subgoal_leaves(registry)          # 범용 v4 시각 서브목표 커밋
        self._plugin_registry = plugin_registry if plugin_registry is not None else default_plugin_registry()
        self._active_plugins = self._plugin_registry.for_card(card)
        self._plugin_registry.apply_leaves(card, registry)
        library = dict(trees.core_library(card))
        self.director = None
        probe_branch = None
        if probe and card.probe_rules().get('allowed'):
            from agent.probe.director import ProbeDirector
            from agent.probe.leaves import register_probe_leaves
            from agent.probe.library import probe_branch as make_probe_branch, probe_library
            register_probe_leaves(registry)
            probes = probe_library(card)
            if probes:
                library.update(probes)
                self.director = ProbeDirector(card, emit, seed=seed)
                probe_branch = make_probe_branch(card)
        if register is not None:
            register(registry)
        self._subgoal_on = subgoal_enabled() if subgoal is None else bool(subgoal)
        library.update(mission_library(card, subgoal=self._subgoal_on))      # 카드에 mission 절이 없으면 빈 사전
        library.update(self._plugin_registry.collect_library(card))
        library.update(extra_library or {})
        self.registry = registry
        self.library = library
        self.subtrees = SubtreeCache(registry, library)
        self.missing_defaults = trees.missing_defaults(card, library)
        root_spec = trees.build_root(card, library, probe_branch, task_subtrees, subgoal=self._subgoal_on)
        self.tree = BehaviorTree(load_tree(root_spec, registry, library))

        self.stuck = StuckMonitor(card)
        self._subgoal_stuck_since_ns: Optional[int] = None
        self._stuck_v5: Any = None
        self._stuck_v5_prev_dx: int = 0
        self._stuck_v5_prev_dy: int = 0
        self._stuck_v5_last_ns: int = 0
        self._stuck_v5_prev_thumb: Optional[str] = None
        self._stuck_v5_alert_ns: int = 0
        self._err_lock = threading.Lock()
        self._stuck_v5_ckpt: Optional[Path] = None
        self._stuck_v5_loading: bool = False
        self._combat_rl: Any = None
        self._combat_rl_ckpt: Optional[Path] = None
        self._combat_rl_loading: bool = False
        self._combat_rl_last_ns: int = 0
        self._combat_rl_last_hit_ns: Optional[int] = None
        self._combat_rl_hits_ns: deque[int] = deque()
        self._combat_rl_hp_frac: Optional[float] = None
        self._combat_rl_hd: Optional[tuple[int, float]] = None
        self._combat_rl_ti: Optional[tuple[int, float, Optional[float]]] = None
        if self._subgoal_on and world_model:
            from agent.perception.vision_bus import default_models_dir
            gid = str(getattr(card, 'game', '') or card.data.get('game', '') or '').strip()
            if gid:
                cand_stk = default_models_dir(gid) / 'stuck_head_v5.pt'
                if cand_stk.is_file():
                    self._stuck_v5_ckpt = cand_stk
                cand_rl = default_models_dir(gid) / 'combat_policy_v5.pt'
                if cand_rl.is_file():
                    self._combat_rl_ckpt = cand_rl
        self.bump = BumpMonitor(card)
        self.recovery = RecoveryMonitor(card, emit)
        self.progress = ProgressMonitor(card, emit)
        # 퀘스트 문구 변화(목표 사건)와 전투 시작·끝. 카드에 mission.quest도 perception.combat도 없으면 만들지 않는다
        self.mission = MissionMonitor(card, emit, subgoal=self._subgoal_on) \
            if (card.mission() or {}).get('quest') is not None or card.combat_hud() is not None else None
        self.input_feed = input_feed(emit) if self.mission is not None else None   # 입력 거절 되먹임(U8c)
        # 거리 변화로 route_bias를 내는 생산자. 카드에 mission.dist_bias와 perception.marker_dist가 모두 있을 때만 만든다
        self.dist_bias = DistBias(card, emit) if dist_bias_enabled(card) else None
        # 경로 끝 고리가 같은 거리에서 되풀이되면 heading 편향을 내는 생산자. mission.loop_heading, perception.marker_dist, perception.quest_marker가 모두 있을 때만 만든다
        self.loop_heading = LoopHeading(card, emit) if loop_heading_enabled(card) else None
        # 위층 목표 아이콘 아래 맴돌이를 재고 벗어나기 구간을 낸다. mission.upper_escape와 perception.quest_marker가 있을 때만
        self.upper_escape = UpperEscape(card, emit) if upper_escape_enabled(card) else None
        # 같은 목표의 사망이 쌓이면 사망·메뉴 화면에서 전략을 고른다(session이 카드 mission.strategy가 켜졌을 때만 만든다)
        self.strategy = strategy
        # 대화를 시작한 뒤(안내·선택 F, 대화 화면) 목표가 바뀌거나 대화 표시 없이 idle_ms가 지날 때까지 bb.talk_hold를 켠다. mission.talk_hold가 있을 때만
        self.talk_hold = TalkHold(card, emit, subgoal=self._subgoal_on) if talk_hold_enabled(card) else None
        # 전투가 아닌 gameplay에서 피해(화상 아이콘, 체력 막대 등장)를 입으면 잠깐 bb.damage_reflex를 켠다. mission.damage가 있을 때만
        self.damage_reflex = DamageReflex(card, emit) if damage_reflex_enabled(card) else None
        # 전투 뒤 사망을 세어 combat_death를 내고, mission.retreat.breakaway가 있으면 이어진 사망 뒤 bb.breakaway를 켠다. mission.retreat이 있을 때만
        self.death_streak = DeathStreak(card, emit) if death_streak_enabled(card) else None
        # 같은 목표에서 진 전투가 이어지면 다음 목숨부터 bb.stealth를 켠다(웅크리기 탭, 전투 밖 달리기 막기). mission.stealth가 있을 때만
        # v4(QA_SUBGOAL=1)에서는 적/사망이 없는 일반 이동 구간의 상시 웅크리기를 막기 위해 최소 2회 전투 사망 뒤에만 은신을 켠다.
        self.stealth = (StealthMode(card, emit, min_deaths=2 if self._subgoal_on else 0)
                        if stealth_enabled(card) else None)
        # 경로가 안 보이기 시작한 시각(bb.route_hidden_since_ns, mission_marker 가드의 route_hidden). mission.marker가 있을 때만
        self.route_hidden = RouteHidden() if 'marker' in (card.mission() or {}) else None
        self.tick_actuator = (StealthFilter(self.actuator, self.bb, blocked_keys(card))
                              if self.stealth is not None else self.actuator)
        # 범용 v4 시각 서브목표 커밋 감시자(QA_SUBGOAL=1 또는 subgoal=True). 켜지면 전용 Advisor를 두고 topo는 끈다
        self._subgoal_advisor: Any = None
        self._own_subgoal_advisor = False
        self.subgoal: Optional[SubgoalMonitor] = None
        if self._subgoal_on:
            if subgoal_advisor is not None:
                self._subgoal_advisor = subgoal_advisor
            elif advisor is not None:
                from agent.slm.advisor import Advisor
                from agent.slm.client import LmStudioClient
                raw_client = getattr(advisor, '_client', None)
                if isinstance(raw_client, LmStudioClient):
                    sg_max_img = raw_client.max_image_size
                    if sg_max_img is None:
                        raw_sz = os.environ.get('QA_VLM_MAX_SIZE', '768x432').strip().lower()
                        if 'x' in raw_sz:
                            parts = raw_sz.split('x', 1)
                            try:
                                sw, sh = int(parts[0]), int(parts[1])
                                if 160 <= sw <= 1920 and 90 <= sh <= 1080:
                                    sg_max_img = (sw, sh)
                            except ValueError:
                                sg_max_img = (768, 432)
                        elif raw_sz not in ('full', 'none', '0'):
                            sg_max_img = (768, 432)
                    sg_client: Any = LmStudioClient(
                        base_url=raw_client.base_url,
                        model=raw_client.model,
                        timeout_s=max(float(raw_client.timeout_s), 12.0),
                        max_image_size=sg_max_img,
                    )
                else:
                    sg_client = raw_client
                if sg_client is not None:
                    self._subgoal_advisor = Advisor(sg_client, clock=clock, emit=emit, deadline_ms=12_000)
                    self._own_subgoal_advisor = True
            self.subgoal = SubgoalMonitor(card, emit, advisor=self._subgoal_advisor, frame_source=source)
        self.local_costmap: Optional[LocalCostmap2D] = LocalCostmap2D() if self.subgoal is not None else None
        self.threat_tracker: Optional[MultiThreatTracker] = MultiThreatTracker() if self.subgoal is not None else None
        self.channel_ctrl: Optional[ChannelController] = ChannelController() if self.subgoal is not None else None
        # 범용 시각 위상 프론티어 탐색기: 카드에 navigation.topo가 있고 월드모델이 켜져 있으며 v4 subgoal이 꺼져 있을 때 활성화
        topo_spec = (card.topo_nav() if world_model and not self._subgoal_on and callable(getattr(card, 'topo_nav', None))
                     else None)
        self.topo: Optional[TopoMonitor] = None
        if isinstance(topo_spec, Mapping):
            topo_fields = {f.name for f in dataclasses.fields(TopoConfig)}
            topo_cfg = TopoConfig(**{k: v for k, v in topo_spec.items() if k in topo_fields})
            min_step_ms = float(topo_spec.get('min_step_ms', 500.0)) if isinstance(topo_spec.get('min_step_ms', 500.0), (int, float)) else 500.0
            self.topo = TopoMonitor(card, emit, config=topo_cfg, frame_source=source, min_step_ms=min_step_ms)
        self._plugin_monitors = self._plugin_registry.collect_monitors(card, emit, self.bb)
        self.slm = SlmBridge(advisor, card, emit, subtree_ok=self.subtrees.ok)
        # 지도(구조형 월드모델의 공간 부분). 게임 카드에 map이 있고 월드모델을 켰을 때만 만든다.
        # 자기 입력으로 자세를 추정하고, 다닌 곳을 노드와 방향 칸으로 남긴다. 틱 스레드만 만진다
        self.space = None
        self.mapper = None
        self.place = None
        loop_cfg = card.loop() if world_model and card.map_config() is not None else None
        visual = world_model and card.map_config() is not None and card.explorer() == 'visual'
        if world_model and card.map_config() is not None:
            odometry = Odometry.from_card(card, clock())
            if visual:
                self.space = SpatialMap(radius_m=MAP_RADIUS_M, trust_ms=MAP_TRUST_MS,
                                        open_min=card.depth().get('open_min', 0.5))
            else:
                self.space = SpatialMap(radius_m=MAP_RADIUS_M, trust_ms=MAP_TRUST_MS)
            closer = None
            if loop_cfg is not None:
                # 돌아온 곳 확인: 카드 섹션 가운데 LoopConfig의 이름과 같은 키만 문턱이다(encoder·hz·note는 아니다).
                # 값이 틀리면 LoopConfig가 던지는 예외가 그대로 나가 조립 때 바로 실패한다
                names = {f.name for f in dataclasses.fields(LoopConfig)}
                closer = LoopCloser(LoopConfig(**{k: v for k, v in loop_cfg.items() if k in names}))
            self.mapper = MapMonitor(odometry, self.space, emit, closer=closer)
            self.actuator.on_intent = odometry.on_intent
        # 표지 기억(M4): 카드에 색 단서(perception.landmarks)가 있고 지도가 켜졌을 때만 만든다. 틱 스레드만 만진다
        self.landmarks = None
        self.landmark_monitor = None
        self.prior: Optional[dict] = None
        if world_model and card.map_config() is not None and card.landmarks():
            self.landmarks = LandmarkMemory()
            self.landmark_monitor = LandmarkMonitor(card, self.landmarks, emit)
            # 지난 실행의 표지: 카드에 있는 종류만 미리 채운다(src='prior'). 없는 종류는 건너뛴다
            seeded = []
            for kind, mark in ((prior or {}).get('landmarks') or {}).items():
                if kind in card.landmarks():
                    self.landmarks.seed(kind, mark['x'], mark['z'], mark['frames'])
                    seeded.append(kind)
            if seeded:
                self.prior = {'map_key': prior.get('map_key'), 'source': prior.get('source'), 'seeded': sorted(seeded)}
        # 화면 탐색: 화면에서 벽·안내·문 신호를 더 읽고, 별도 스레드의 깊이 지각이 블랙보드 view를 채운다
        self.depth = None
        self._depth_started = False                  # run()이 깊이 지각의 스레드를 시작했다
        if visual:
            from agent.perception import freespace
            extra_signals = [*(extra_signals or []), freespace.make_signals(card.data)]
        # 깊이 지각은 화면 탐색이 아니어도 카드에 perception.depth 절이 있으면 켠다(지도·explorer 없이. 월드모델은 켜져 있어야 한다)
        depth_card = (card.data.get('perception') or {}).get('depth') is not None
        if visual or (world_model and depth_card):
            if depth is None:
                from agent.perception.depth import GRID, DepthPerception
                cfg = card.depth()
                # 몸 yaw(마우스 회전 합 / 도당 단위)·마지막 회전 시각·이동 키 누름. 카드에 controls.look.units_per_degree(양수)가 있을 때만 준다
                upd = (card.control('look') or {}).get('units_per_degree')
                upd = upd if isinstance(upd, (int, float)) and not isinstance(upd, bool) and upd > 0 else None
                keys = {n: c['key'] for n, c in ((n, card.control(n)) for n in ('forward', 'back', 'left', 'right', 'sprint'))
                        if c and c.get('key')}
                move_keys = set(keys.values())
                def _held_moves() -> set:
                    # 깊이 스레드가 읽는 동안 틱 스레드가 눌린 키 dict를 바꾸면 RuntimeError라 한 번 다시 읽고, 또 실패하면 안 움직인다고 본다
                    for _ in range(2):
                        try:
                            return self.actuator.held(clock()) & move_keys
                        except RuntimeError:
                            pass
                    return set()
                def _yaw() -> tuple:
                    # (몸 yaw, 마지막 회전 시각, 이동 키 누름, (몸 기준 이동 방향 도 | None, 달리기))
                    down = _held_moves()
                    on = {n: keys.get(n) in down for n in ('forward', 'back', 'left', 'right', 'sprint')}
                    ahead, side = on['forward'] - on['back'], on['right'] - on['left']
                    offset = math.degrees(math.atan2(side, ahead)) if ahead or side else None
                    return (self.actuator.look_dx_total / upd, self.actuator.last_look_ns, bool(down),
                            (offset, on['sprint']))
                motion = None
                minimap = card.minimap_route()
                if minimap is not None:
                    from agent.perception.motion import MotionTracker
                    motion = MotionTracker(minimap['roi'])
                self.depth = DepthPerception(
                    source, self.bb, clock=clock, emit=emit, hz=cfg['hz'], strips=cfg['strips'],
                    hfov_deg=cfg.get('hfov_deg', card.camera()['hfov_deg']), model_name=cfg['model'],
                    short_side=cfg['short_side'], grid=cfg.get('grid', GRID), fp16=cfg.get('fp16', True),   # 틀린 값은 생성자가 ValueError
                    yaw=_yaw if upd else None, motion=motion)
            elif depth is not False:
                self.depth = depth
        # 돌아온 곳 확인: 따로 도는 장소 지각이 블랙보드 place_vec를 채운다. 생성만으로는 인코더를 올리지 않는다
        if loop_cfg is not None:
            if place is None:
                from agent.perception.place import PlacePerception
                self.place = PlacePerception(source, self.bb, encoder_name=loop_cfg['encoder'],
                                             hz=loop_cfg['hz'], clock=clock)
            elif place is not False:
                self.place = place
        # 공용 시각 백본 + 경량 판정 헤드 버스(v5.0: DINOv2+LoRA 1회 forward -> vision/affordance/visual_aim)
        # 생성만으로는 가중치를 올리지 않으며 run()의 비동기 스레드에서만 로드한다.
        self.vision_bus: Any = None
        if vision_bus is not False:
            if vision_bus is not None:
                self.vision_bus = vision_bus
            elif self._subgoal_on and world_model:
                from agent.perception.vision_bus import VisionBus, default_models_dir, vision_bus_enabled
                if vision_bus_enabled(default=True):
                    game_id = str(getattr(card, 'game', '') or card.data.get('game', '') or '').strip()
                    if game_id:
                        mdir = default_models_dir(game_id)
                        if mdir.is_dir() and (
                            (mdir / 'active_adapter.json').is_file()
                            or (mdir / 'affordance_head_v5.pt').is_file()
                            or (mdir / 'visual_enemy_aim_v38.pt').is_file()
                        ):
                            self.vision_bus = VisionBus(
                                source, self.bb, models_dir=mdir,
                                hfov_deg=float(card.camera().get('hfov_deg', 80.0)),
                                clock=clock, emit=emit,
                            )
        # 빠른 지각 신호: 카드가 고른 탐지기(perception.registry). 앞에 두어 호출자의 신호가 덮어쓸 수 있다
        route_spec, marker_spec = card.minimap_route(), card.quest_marker()
        self.route_stats: Optional[dict] = {} if route_spec is not None else None
        built = registry_signals.build_signals(card)
        plugin_signals = self._plugin_registry.collect_signals(card)
        # 스레드나 모델을 가진 탐지기는 함수에 close()를 둔다. shutdown이 부른다
        self._signal_closers = [fn.close for fn in (*built, *plugin_signals) if callable(getattr(fn, 'close', None))]
        extra_signals = [*built, *plugin_signals, *(extra_signals or [])]
        # E1a (v5.39/v5.55): Align subgoal FastPerception cap to 30 Hz capture cadence (QA_PERC_HZ still overrides)
        perc_hz = float(hz)
        raw_phz = os.environ.get('QA_PERC_HZ', '').strip()
        if raw_phz:
            try:
                v_phz = float(raw_phz)
                if math.isfinite(v_phz) and v_phz >= 1.0:
                    perc_hz = v_phz
            except ValueError:
                pass
        elif self._subgoal_on and perc_hz > 30.0:
            perc_hz = 30.0
        self.perception = FastPerception(
            source, classifier or build_classifier(card), self._on_observation,
            clock=clock, emit=emit, hz=perc_hz, extra_signals=extra_signals,
            motion_roi=card.motion_roi())
        # 느린 지각: 화면의 글자(과제 문구, 상호작용 안내)를 읽는다. OCR이 없으면 글자 없이 돈다
        rois = (card.data.get('screen') or {}).get('text_rois') or {}
        self.slow = None
        if rois:
            try:
                self.slow = SlowPerception(source, rois, ocr or TesseractOcr(lang=card.ocr_lang(), preprocess=True), self.bb,
                                           clock=clock, emit=emit)
            except OcrUnavailable:
                self.slow = None
        # 마커 거리 글자: 카드에 perception.marker_dist와 quest_marker가 모두 있을 때만 읽는다. 숫자만 읽는 OCR을 따로 둔다
        dist_spec = card.marker_dist()
        self.marker_dist = None
        if dist_spec is not None and marker_spec is not None:
            from agent.perception.marker_dist import DistParams, MarkerDistReader
            from agent.perception.quest_marker import MarkerParams
            try:
                # marker_ocr: 시험이 넘기는 대역(read(image) -> str). 없으면 숫자 전용 Tesseract를 만든다
                dist_ocr = marker_ocr or TesseractOcr(lang='eng', psm=7, preprocess=False,
                                                      config=['-c', f"tessedit_char_whitelist={dist_spec['chars']}"])
                self.marker_dist = MarkerDistReader(source, MarkerParams.from_spec(marker_spec),
                                                    DistParams.from_spec(dist_spec), dist_ocr, self.bb,
                                                    clock=clock, emit=emit)
            except OcrUnavailable:
                self.marker_dist = None
        self.services = {
            'card': card, 'world': self.world, 'expect': self.expect, 'probe': self.director,
            'slm': self.slm, 'frame_source': source, 'subtrees': self.subtrees, 'seed': seed,
            'map': self.space, 'landmarks': self.landmarks, 'prior': self.prior,
            'topo_graph': self.topo.graph if self.topo is not None else None,
            'topo_monitor': self.topo,
            'subgoal_monitor': self.subgoal,
            'local_costmap': self.local_costmap,
            'threat_tracker': self.threat_tracker,
            'channel_controller': self.channel_ctrl,
            # 깊이 지각이 올라오는 중이면 탐색이 첫 view를 기다린다. 없거나 쓸 수 없게 되면 기다리지 않는다
            'view_pending': lambda: (self._depth_started and self.depth is not None
                                     and bool(getattr(self.depth, 'available', False))),
            'plan_choices': sorted(n for n in library if n.startswith('task_')),
            'route_stats': self.route_stats,
        }
        self.ticks = 0
        self._last_tick_ns: Optional[int] = None
        self._last_status = Status.FAILURE
        self._obs_cond = threading.Condition()
        self._obs_seq = 0

    # ------------------------------------------------------------ 지각 → 믿음

    def _on_observation(self, obs: Observation) -> None:
        """지각 스레드(또는 인라인)에서 불린다. 믿음 갱신은 여기서만 한다."""
        hint = self.bb.get('slm_hint')
        if hint and obs.t_ns <= hint['until_ns'] and (obs.state == 'unknown' or obs.confidence < 0.5):
            obs = Observation(obs.t_ns, obs.frame_id, hint['state'], 0.9, obs.signals)
        belief = self.beliefs.update(obs)
        self.bb.update({'obs': obs, 'belief': belief})
        with self._obs_cond:
            self._obs_seq += 1
            self._obs_cond.notify_all()

    # ------------------------------------------------------------ 한 틱

    def tick(self) -> Status:
        now = self.clock()
        if self.inline_perception:
            self.perception.step()
            if self.slow is not None:
                self.slow.step()                  # 시험용. 실제 실행에서는 따로 도는 스레드다
            if self.marker_dist is not None:
                self.marker_dist.step()
        frame = self.source.latest()
        obs = self.bb.get('obs')
        # 눈먼 상태는 캡처가 멎었을 때만이 아니다. 지각이 멎어 관측이 낡아도 행동의 근거가 없다(I7)
        capture_age = frame.age_ms(now) if frame is not None else BLIND_AGE_MS
        obs_age = (now - obs.t_ns) / 1e6 if obs is not None else BLIND_AGE_MS
        self.bb.set('frame_age_ms', max(capture_age, obs_age))

        snap = self.bb.snapshot()
        belief = snap['belief']
        try:
            self._monitors(snap, belief, now)
        except Exception as exc:                  # noqa: BLE001  감시자 하나가 틀려도 게임 진행은 이어 간다
            with self._err_lock:
                self.monitor_errors += 1
                self.last_monitor_error = f'{type(exc).__name__}: {exc}'
        if self.mapper is not None:
            try:                                  # 지도가 틀려도 다른 감시자와 게임 진행은 이어 간다
                pose = self.mapper.update(snap, self.bb.get('blocked'), now)
                self.bb.set('pose', pose)
                if self.landmark_monitor is not None and pose is not None:
                    self.bb.set('cues', self.landmark_monitor.update(snap, pose, self.actuator.last_look_ns, now))
            except Exception as exc:              # noqa: BLE001
                with self._err_lock:
                    self.monitor_errors += 1
                    self.last_monitor_error = f'{type(exc).__name__}: {exc}'

        snap = self.bb.snapshot()
        if self.director is not None:
            try:
                self.director.update(snap, now)
            except Exception as exc:              # noqa: BLE001
                with self._err_lock:
                    self.monitor_errors += 1
                    self.last_monitor_error = f'{type(exc).__name__}: {exc}'
        ctx = TickContext(self.bb, snap, now, self.tick_actuator, self.emit, self.services)
        status = self.tree.tick(ctx)

        end = self.clock()
        dt_ms = (now - self._last_tick_ns) / 1e6 if self._last_tick_ns is not None else 0.0
        self.emit('runtime', 'tick_stats', {
            'dt_ms': dt_ms, 'tick_ms': (end - now) / 1e6,
            'frame_age_ms': min(snap['frame_age_ms'], BLIND_REPORT_MS)})
        self._last_tick_ns = now
        self._last_status = status
        self.ticks += 1
        return status

    def _monitors(self, snap: Mapping[str, Any], belief, now: int) -> None:
        forbidden = self.card.is_forbidden(belief.state)
        if forbidden:
            self.forbidden_entered = True         # 세션 실행기가 이것을 보고 세션을 멈춘다
        self.bb.set('forbidden', forbidden)
        self.expect.observe(belief, now)
        stuck = self.stuck.update(snap, self.actuator, now)
        over = self.recovery.update(belief, stuck, now, by_place=self.stuck.by_place)
        if over == 'stuck':
            self.stuck.give_up(now)
            stuck = False
        # Under QA_SUBGOAL=1, cap each blind unstuck burst to ~8.5s (1 ladder cycle) then yield 15s
        # to visual subgoal recovery so unstuck never starves subgoal_commit for 60s.
        if self._subgoal_on:
            if stuck:
                if self._subgoal_stuck_since_ns is None:
                    self._subgoal_stuck_since_ns = now
                elif (now - self._subgoal_stuck_since_ns) / 1e6 >= 8_500.0:
                    self.stuck.give_up(now, quiet_ms=15_000.0)
                    self._subgoal_stuck_since_ns = None
                    stuck = False
            else:
                self._subgoal_stuck_since_ns = None
        self.bb.set('stuck', stuck)
        if belief.state_class in ('death', 'dead', 'loading'):
            # Reset per-life recoil EMA and locked-prompt memory on death/load transitions
            if self.bb.get('combat_recoil_ema') is not None:
                self.bb.set('combat_recoil_ema', {})
            lmem = self.bb.get('_locked_prompt_mem')
            if lmem is not None and callable(getattr(lmem, 'clear', None)):
                lmem.clear()
        if self.vision_bus is not None and belief.state_class == 'gameplay':
            aff_cur = snap.get('affordance')
            aff_t = getattr(aff_cur, 't_ns', None) if aff_cur is not None else None
            if (isinstance(aff_t, (int, float)) and 0.0 <= (now - float(aff_t)) / 1e6 <= 800.0
                    and (now - getattr(self, '_last_aff_hint_ns', 0)) >= 1_000_000_000):
                probs = getattr(aff_cur, 'probs', None)
                if probs is not None and getattr(probs, 'shape', None) == (16, 4):
                    self._last_aff_hint_ns = now
                    self.emit('vision', 'affordance_hint', {
                        'conf': round(float(aff_cur.confidence), 3),
                        'walk': [round(float(v), 2) for v in probs[:, 0]],
                        'climb': [round(float(v), 2) for v in probs[:, 1]],
                        'trap': [round(float(v), 2) for v in probs[:, 2]],
                        'head': [round(float(v), 2) for v in probs[:, 3]],
                    })
        if self._stuck_v5 is not None:
            if belief.state_class != 'gameplay':
                self._stuck_v5.reset()
                self._stuck_v5_prev_thumb = None
                self._stuck_v5_last_ns = 0
                self._stuck_v5_prev_dx = int(getattr(self.actuator, 'look_dx_total', 0) or 0)
                self._stuck_v5_prev_dy = int(getattr(self.actuator, 'look_dy_total', 0) or 0)
            elif (now - self._stuck_v5_last_ns) >= 100_000_000:
                # v5.31 L2: Throttle StuckWindowTracker to 10 Hz (20 steps = 2.0s), matching its training cadence
                self._stuck_v5_last_ns = now
                from agent.perception.stuck_head import encode_step
                from agent.world.subgoal_memory import depth_open_sectors, thumb_diff
                obs_s = getattr(snap.get('obs'), 'signals', None) or {}
                held_now = self.actuator.held(now)
                cur_dx = int(getattr(self.actuator, 'look_dx_total', 0) or 0)
                cur_dy = int(getattr(self.actuator, 'look_dy_total', 0) or 0)
                ddx = abs(cur_dx - self._stuck_v5_prev_dx)
                ddy = abs(cur_dy - getattr(self, '_stuck_v5_prev_dy', 0))
                self._stuck_v5_prev_dx = cur_dx
                self._stuck_v5_prev_dy = cur_dy
                rt = obs_s.get('route_thumb')
                td = float(getattr(self, '_stuck_v5_td', 0.0)) * 0.85
                if isinstance(rt, str) and rt:
                    if self._stuck_v5_prev_thumb is not None:
                        dval = thumb_diff(self._stuck_v5_prev_thumb, rt)
                        if dval is not None:
                            td = float(dval)
                    self._stuck_v5_prev_thumb = rt
                self._stuck_v5_td = td
                ds = depth_open_sectors(snap.get('view'), now_ns=now)
                fb_val = snap.get('front_blocked')
                slm_busy = bool(self.subgoal is not None and self.subgoal.vlm_busy())
                svec = encode_step(
                    move_key=bool(held_now & {'w', 'a', 's', 'd'}),
                    fwd_key=('w' in held_now),
                    jump_tap=('space' in held_now),
                    abs_dx=ddx,
                    abs_dy=ddy,
                    motion=float(obs_s.get('self_motion') or 0.0) if isinstance(obs_s.get('self_motion'), (int, float)) else 0.0,
                    thumb_delta=td,
                    front_blocked=bool(fb_val) if isinstance(fb_val, bool) else (bool(ds.front_blocked) if ds is not None else False),
                    ceiling_close=0.0,  # kept aligned with offline timeline training distribution
                    slm_waiting=slm_busy,
                )
                sp = self._stuck_v5.push(svec, now)
                if sp is not None:
                    self.bb.set('stuck_v5', {
                        't_ns': now,
                        'p_stuck': round(sp.p_stuck_physical, 3),
                        'p_false_freeze': round(sp.p_false_freeze, 3),
                        'streak_ms': round(self._stuck_v5.stuck_streak_ms, 1),
                    })
                    if (
                        sp.p_stuck_physical >= self._stuck_v5.stuck_thresh
                        and sp.p_false_freeze < 0.50
                        and self._stuck_v5.stuck_streak_ms >= 3_000.0
                        and (now - self._stuck_v5_alert_ns) >= 5_000_000_000
                    ):
                        self._stuck_v5_alert_ns = now
                        self.emit('runtime', 'stuck_v5_alert', {
                            'p_stuck': round(sp.p_stuck_physical, 3),
                            'p_false_freeze': round(sp.p_false_freeze, 3),
                            'streak_ms': round(self._stuck_v5.stuck_streak_ms, 1),
                        })
        self.bb.set('blocked', self.bump.update(snap, self.actuator, now))
        self.progress.update(snap, self.actuator, now)
        self.bb.set('last_progress_ns', self.progress.last_progress_ns)
        self.slm.poll(self.bb, now)
        if self.input_feed is not None:
            self.bb.set('input_events', self.input_feed())
        if self.mission is not None:
            cur_lxy = (
                int(getattr(self.actuator, 'look_dx_total', 0) or 0),
                int(getattr(self.actuator, 'look_dy_total', 0) or 0),
            )
            self.mission.update(snap, now, self.bb, look_xy=cur_lxy)
        if self._combat_rl is not None:
            try:
                if belief.state_class != 'gameplay':
                    if belief.state_class in ('death', 'dead', 'loading', 'menu', 'main_menu'):
                        self._combat_rl_hits_ns.clear()
                    self._combat_rl_hp_frac = None
                    self._combat_rl_hd = None
                    self._combat_rl_ti = None
                else:
                    obs_rl = getattr(snap.get('obs'), 'signals', None) or {}
                    from agent.perception.combat_policy_v5 import _is_finite, encode_combat_state
                    hf_raw = obs_rl.get('hp_frac')
                    if _is_finite(hf_raw) and 0.0 <= float(hf_raw) <= 1.2:
                        self._combat_rl_hp_frac = min(1.0, float(hf_raw))
                    if obs_rl.get('combat') is True and (now - self._combat_rl_last_ns) >= 100_000_000:
                        self._combat_rl_last_ns = now
                        from agent.perception.depth import depth_cues, threat_cues
                        h_ns = self.bb.get('hit_ns')
                        if _is_finite(h_ns):
                            h_int = int(h_ns)
                            if self._combat_rl_last_hit_ns is None or h_int > self._combat_rl_last_hit_ns:
                                self._combat_rl_last_hit_ns = h_int
                                self._combat_rl_hits_ns.append(h_int)
                            hit_age_s: Optional[float] = max(0.0, (now - h_int) / 1e9)
                        else:
                            hit_age_s = None
                        while self._combat_rl_hits_ns and (now - self._combat_rl_hits_ns[0]) > 5_000_000_000:
                            self._combat_rl_hits_ns.popleft()
                        hd_raw = obs_rl.get('hit_direction_deg')
                        if _is_finite(hd_raw):
                            self._combat_rl_hd = (now, float(hd_raw))
                        hd_val = (self._combat_rl_hd[1]
                                  if self._combat_rl_hd is not None and (now - self._combat_rl_hd[0]) <= 1_500_000_000
                                  else None)
                        tab, tad = obs_rl.get('threat_alert_bearing_deg'), obs_rl.get('threat_alert_dist')
                        tib, tid = obs_rl.get('threat_icon_bearing_deg'), obs_rl.get('threat_icon_dist')
                        if _is_finite(tab):
                            self._combat_rl_ti = (now, float(tab), float(tad) if _is_finite(tad) else None)
                        elif _is_finite(tib):
                            self._combat_rl_ti = (now, float(tib), float(tid) if _is_finite(tid) else None)
                        ti_ok = self._combat_rl_ti is not None and (now - self._combat_rl_ti[0]) <= 1_500_000_000
                        dc = depth_cues(snap, now)
                        tc = threat_cues(snap, now)
                        es = obs_rl.get('enemy_seen') is True
                        ec = obs_rl.get('enemy_chevron') is True
                        ev_cov = obs_rl.get('enemy_cover') is True
                        eyaw = (obs_rl.get('enemy_yaw') if es else
                                obs_rl.get('enemy_chevron_yaw') if ec else
                                obs_rl.get('enemy_cover_yaw') if ev_cov else None)
                        cvec = encode_combat_state(
                            hp_frac=self._combat_rl_hp_frac,
                            hit_age_s=hit_age_s,
                            hit_count_5s=float(len(self._combat_rl_hits_ns)),
                            hit_dir_deg=hd_val,
                            enemy_seen=es,
                            enemy_chevron=ec,
                            enemy_cover=ev_cov,
                            enemy_yaw_deg=eyaw,
                            reticle_state=obs_rl.get('reticle_state'),
                            threat_icon_bearing_deg=self._combat_rl_ti[1] if ti_ok else None,
                            threat_icon_dist_px=self._combat_rl_ti[2] if ti_ok else None,
                            front_blocked=dc.get('front_blocked'),
                            side_open_left=dc.get('side_open_left'),
                            side_open_right=dc.get('side_open_right'),
                            threat_dist_m=tc.get('threat_dist_m'),
                        )
                        self.bb.set('combat_tactics', self._combat_rl.predict(cvec, t_ns=now).to_bb())
            except Exception as ex:              # noqa: BLE001
                with self._err_lock:
                    self.monitor_errors += 1
                    self.last_monitor_error = f'combat_rl_pred: {type(ex).__name__}: {ex}'
        if self.talk_hold is not None:                # 감시자 뒤: 같은 틱에 바뀐 bb.objective를 본다
            self.talk_hold.update(snap, now, self.bb)
        if self.damage_reflex is not None:
            self.damage_reflex.update(snap, now, self.bb)
        if self.death_streak is not None:             # 감시자 뒤: 같은 틱의 bb.combat_since_ns·objective를 본다
            self.death_streak.update(snap, now, self.bb)
        if self.stealth is not None:                  # DeathStreak 뒤: 같은 틱의 bb.breakaway.deaths를 본다
            self.stealth.update(snap, now, self.bb)
        if self.route_hidden is not None:
            self.route_hidden.update(snap, now, self.bb)
        # heading을 먼저 돌린다: 같은 틱에 낸 유효한 heading 편향을 DistBias가 보고 양보한다(버려질 dist 편향·사건을 안 낸다)
        if self.loop_heading is not None:
            self.loop_heading.update(snap, now, self.bb, last_look_ns=getattr(self.actuator, 'last_look_ns', None))
        if self.dist_bias is not None:
            self.dist_bias.update(snap, now, self.bb)
        if self.upper_escape is not None:
            self.upper_escape.update(snap, now, self.bb, look_total=getattr(self.actuator, 'look_dx_total', None))
        if self.topo is not None:
            self.topo.update(snap, now, self.bb, look_total=getattr(self.actuator, 'look_dx_total', None))
        if self.subgoal is not None:
            self.subgoal.update(snap, now, self.bb, look_total=getattr(self.actuator, 'look_dx_total', None),
                                bumps=self.bump.count)
        if self.local_costmap is not None or self.threat_tracker is not None:
            cur_snap = self.bb.snapshot()
            look_spec = self.card.control('look') or {}
            upd = look_spec.get('units_per_degree')
            dx_tot = getattr(self.actuator, 'look_dx_total', None)
            cur_yaw = (dx_tot / float(upd)) if (
                isinstance(dx_tot, int) and not isinstance(dx_tot, bool)
                and isinstance(upd, (int, float)) and not isinstance(upd, bool) and math.isfinite(upd) and upd > 0
            ) else None
            bel = cur_snap.get('belief')
            in_gp = getattr(bel, 'state_class', None) == 'gameplay' and not cur_snap.get('forbidden')
            if self.local_costmap is not None:
                held = self.actuator.held(now)
                fk = (self.card.control('forward') or {}).get('key')
                bk = (self.card.control('back') or {}).get('key')
                rk = (self.card.control('right') or {}).get('key')
                lk = (self.card.control('left') or {}).get('key')
                sk = (self.card.control('sprint') or {}).get('key')
                mf = (1.0 if (fk and fk in held) else 0.0) - (1.0 if (bk and bk in held) else 0.0)
                ms = (1.0 if (rk and rk in held) else 0.0) - (1.0 if (lk and lk in held) else 0.0)
                self.local_costmap.update(
                    cur_snap, now, cur_yaw, move_fwd=mf, move_side=ms,
                    sprinting=bool(sk and sk in held),
                    blocked=cur_snap.get('blocked') is True,
                    in_gameplay=in_gp,
                )
            if self.threat_tracker is not None:
                if in_gp:
                    self.threat_tracker.update(
                        cur_snap, now, cur_yaw,
                        last_look_ns=getattr(self.actuator, 'last_look_ns', None),
                    )
                else:
                    self.threat_tracker.reset()
        for pmon in self._plugin_monitors:
            pmon.update(snap, now, self.bb)
        if self.strategy is not None:                 # 맨 뒤: 예외가 나도 앞 감시자는 돈다
            self.strategy.update(snap, now, self.bb, self.services)

    # ------------------------------------------------------------ 실행

    def run(self, stop: threading.Event, seconds: Optional[float] = None) -> None:
        """hz로 틱을 돈다. stop이 서거나 seconds가 지나면 끝낸다. 끝날 때 전부 뗀다."""
        period_ns = int(1e9 / self.hz)
        t_end = self.clock() + int(seconds * 1e9) if seconds is not None else None
        if not self.inline_perception:
            self.perception.start()
            if self.slow is not None:
                self.slow.start()
            if self.marker_dist is not None:
                self.marker_dist.start()
            if self.depth is not None:
                self.depth.start()
                self._depth_started = True
            if self.place is not None:
                self.place.start()
            if self.vision_bus is not None:
                self.vision_bus.start()
            if self._stuck_v5 is None and self._stuck_v5_ckpt is not None and not self._stuck_v5_loading:
                self._stuck_v5_loading = True
                # Load lightweight CPU checkpoint on a daemon thread so run() never stalls or eats t_end (I1)
                ckpt_ref = self._stuck_v5_ckpt
                def _load_stuck_bg() -> None:
                    try:
                        from agent.perception.stuck_head import StuckWindowTracker, TemporalStuckHead
                        self._stuck_v5 = StuckWindowTracker(TemporalStuckHead.load(ckpt_ref))
                    except Exception as ex:
                        with self._err_lock:
                            self.monitor_errors += 1
                            self.last_monitor_error = f'stuck_v5: {type(ex).__name__}: {ex}'
                    finally:
                        self._stuck_v5_loading = False
                threading.Thread(target=_load_stuck_bg, name='stuck-v5-load', daemon=True).start()
            if self._combat_rl is None and self._combat_rl_ckpt is not None and not self._combat_rl_loading:
                self._combat_rl_loading = True
                rl_ref = self._combat_rl_ckpt
                def _load_rl_bg() -> None:
                    try:
                        from agent.perception.combat_policy_v5 import CombatPolicyHead
                        self._combat_rl = CombatPolicyHead.load(rl_ref)
                    except Exception as ex:
                        with self._err_lock:
                            self.monitor_errors += 1
                            self.last_monitor_error = f'combat_rl: {type(ex).__name__}: {ex}'
                    finally:
                        self._combat_rl_loading = False
                threading.Thread(target=_load_rl_bg, name='combat-rl-load', daemon=True).start()
        try:
            event_driven = (not self.inline_perception) and isinstance(stop, threading.Event)
            min_gap_ns = period_ns // 4
            next_ns = self.clock()
            while not stop.is_set():
                now = self.clock()
                if t_end is not None and now >= t_end:
                    break
                obs_seq = self._obs_seq
                self.tick()
                next_ns += period_ns
                after = self.clock()
                wait = (next_ns - after) / 1e9
                if wait <= 0:
                    next_ns = after               # 밀렸으면 따라잡으려 하지 않는다
                elif event_driven:
                    earliest_ns = now + min_gap_ns
                    with self._obs_cond:
                        has_new_obs = self._obs_seq != obs_seq
                    if not has_new_obs and after < earliest_ns:
                        stop.wait(min(wait, (earliest_ns - after) / 1e9))
                    while not stop.is_set():
                        rem_s = (next_ns - self.clock()) / 1e9
                        if rem_s <= 0.0:
                            break
                        with self._obs_cond:
                            if self._obs_seq != obs_seq:
                                next_ns = self.clock()
                                break
                            self._obs_cond.wait(min(rem_s, 0.05))
                else:
                    stop.wait(wait)
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        with self._obs_cond:
            self._obs_cond.notify_all()
        ctx = TickContext(self.bb, self.bb.snapshot(), self.clock(), self.actuator, self.emit, self.services)
        self.tree.halt(ctx)
        if self.channel_ctrl is not None:
            self.channel_ctrl.release_all(ctx)
        self.actuator.release_all()
        if not self.inline_perception:
            self.perception.stop()
            if self.slow is not None:
                self.slow.stop()
            if self.marker_dist is not None:
                self.marker_dist.stop()
            if self.depth is not None:
                self.depth.stop()
            if self.place is not None:
                self.place.stop()
            if self.vision_bus is not None:
                self.vision_bus.stop()
        if self._own_subgoal_advisor and self._subgoal_advisor is not None:
            try:
                self._subgoal_advisor.stop()
            except Exception as ex:
                self.monitor_errors += 1
                self.last_monitor_error = f'{type(ex).__name__}: {ex}'
        for close in self._signal_closers:
            try:
                close()
            except Exception as ex:      # 탐지기 하나가 못 닫혀도 나머지는 닫는다
                self.monitor_errors += 1
                self.last_monitor_error = f'{type(ex).__name__}: {ex}'

    def report(self) -> dict:
        return {
            'ticks': self.ticks,
            'world_model': self.world_model,
            'map': {**self.space.stats(), **self.mapper.stats(), 'hook_errors': self.actuator.hook_errors}
            if self.mapper is not None else None,
            'landmarks': {**self.landmark_monitor.stats(), 'memory': self.landmarks.stats()}
            if self.landmark_monitor is not None else None,
            'prior': self.prior,
            'tree_errors': self.tree.error_count,
            'monitor_errors': self.monitor_errors,
            'last_monitor_error': self.last_monitor_error,
            'forbidden_entered': self.forbidden_entered,
            'last_error': self.tree.last_error,
            'missing_defaults': self.missing_defaults,
            'recovery_failed': list(self.recovery.failed),
            'place_stuck': self.stuck.place_count,
            'intents_sent': self.actuator.sent,
            'intents_refused': self.actuator.refused,
            'slm': {'asked': self.slm.asked, 'applied': self.slm.applied, 'discarded': self.slm.discarded},
            'probe': self.director.stats() if self.director is not None else None,
            'perception': self.perception.stats(),
            'slow_perception': self.slow.stats() if self.slow is not None else None,
            'marker_dist': self.marker_dist.stats() if self.marker_dist is not None else None,
            'depth_perception': self.depth.stats() if self.depth is not None else None,
            'place_perception': self.place.stats() if self.place is not None else None,
            'vision_bus': self.vision_bus.stats() if self.vision_bus is not None else None,
            'goal': self.bb.get('goal'),
            'bumps': self.bump.count,
            'goal_done': self.bb.get('goal_done'),
            'route': dict(self.route_stats) if self.route_stats is not None else None,
            'mission': self.mission.stats() if self.mission is not None else None,
            'talk_hold': self.talk_hold.stats() if self.talk_hold is not None else None,
            'damage_reflex': self.damage_reflex.stats() if self.damage_reflex is not None else None,
            'breakaway': self.death_streak.stats() if self.death_streak is not None else None,
            'stealth': ({**self.stealth.stats(), 'dropped': self.tick_actuator.dropped}
                        if self.stealth is not None else None),
            'dist_bias': self.dist_bias.stats() if self.dist_bias is not None else None,
            'loop_heading': self.loop_heading.stats() if self.loop_heading is not None else None,
            'upper_escape': self.upper_escape.stats() if self.upper_escape is not None else None,
            'topo_nav': self.topo.stats() if self.topo is not None else None,
            'subgoal': self.subgoal.stats() if self.subgoal is not None else None,
            'local_costmap': self.local_costmap.stats() if self.local_costmap is not None else None,
            'threat_tracker': self.threat_tracker.stats() if self.threat_tracker is not None else None,
            'plugins': [p.name for p in self._active_plugins],
            'strategy': self.strategy.stats() if self.strategy is not None else None,
        }
