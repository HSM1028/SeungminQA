"""공통 서브트리와 루트 트리.

루트의 우선순위: 안전 > 눈먼 상태 > 금지 상태 > 복귀 > 막힘 > 탐침 > 계획 > 과제 > 기본 진행.
모든 상태 부류에 기본 행동이 있다(불변식 I2). 복귀가 과제를 선점한다(I4).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from agent.contracts import STATE_CLASSES
from agent.runtime.leaves import look_units

RECOVER_CLASSES = ('loading', 'cutscene', 'dialog', 'menu', 'dead', 'unknown')
PLAN_TIMEOUT_MS = 60_000
MENU_BACK_SETTLE_MS = 1500
# menu_back(Esc)은 믿음 신뢰도가 이 값 이상일 때만 누른다(규칙 0.9, 확신 있는 kNN). 낮은 확신 메뉴 판정에서 Esc는
# 게임 화면이면 진짜 일시정지 메뉴를 연다(16차 20261205-054241: kNN 0.52 오분류 → Esc 14번 고리)
MENU_BACK_MIN_CONFIDENCE = 0.6
# 컷신 건너뛰기 안전망: skip을 CUTSCENE_SKIP_TRIES번(CUTSCENE_SKIP_EVERY_MS 간격, 약 30초) 눌러도 믿음이 cutscene이면
# 효과 없음으로 보고 cutscene_skip_ineffective를 내고 CUTSCENE_HANDOVER_MS 동안 시간 기반 탐색(explore_forward → unstuck)을 돈 뒤
# 다시 건너뛰기부터 한다.
# 컷신을 게임 화면으로 잘못 읽은 경우(19차 20261205-063440: 809초 동안 Space 266번)를 버틴다. 진짜 긴 컷신에서 이동 입력은 해가 없다
CUTSCENE_SKIP_TRIES = 10
CUTSCENE_SKIP_EVERY_MS = 3000
CUTSCENE_HANDOVER_MS = 60_000
ROUTE_DETOUR_MS = 4000


# ---------------------------------------------------------------- 스펙 조각

def seq(name: str, *children: dict) -> dict:
    return {'type': 'Sequence', 'name': name, 'children': list(children)}


def guard(name: str, condition: dict, body: dict) -> dict:
    """조건이 참인 동안만 body를 돈다. 조건을 매 틱 다시 보고, 거짓이 되면 body를 halt한다."""
    return {'type': 'ReactiveSequence', 'name': name, 'children': [condition, body]}


def fallback(name: str, *children: dict) -> dict:
    return {'type': 'Fallback', 'name': name, 'children': list(children)}


def cond(condition: str, **args: Any) -> dict:
    return {'type': 'Condition', 'condition': condition, 'args': args}


def act(action: str, **args: Any) -> dict:
    return {'type': 'Action', 'action': action, 'args': args}


def timeout(ms: float, child: dict) -> dict:
    return {'type': 'Timeout', 'ms': ms, 'child': child}


def cooldown(ms: float, child: dict) -> dict:
    return {'type': 'Cooldown', 'ms': ms, 'child': child}


def subtree(ref: str) -> dict:
    return {'type': 'Subtree', 'ref': ref}


# ---------------------------------------------------------------- 공통 서브트리

def _look_units(card, degrees: float) -> int:
    return look_units(card, degrees)


def _unstuck(card) -> dict:
    """막힘 사다리: 짧은 뒤로+회전 → 점프+앞으로 → 옆걸음 → 반대 방향."""
    steps = [
        act('hold_control', name='back', ms=250),
        act('look', dx=_look_units(card, 75)),  # 75+180=255 deg: gcd(255,360)=15 (24 headings vs 3-cycle at 60)
    ]
    if card.control('jump'):
        steps += [act('control', name='jump'), act('hold_control', name='forward', ms=1000)]
    else:
        steps += [act('hold_control', name='forward', ms=1200)]
    if card.control('left') and card.control('right'):
        steps += [
            act('hold_control', name='left', ms=700),
            act('hold_control', name='forward', ms=1000),
            act('hold_control', name='right', ms=1400),
            act('hold_control', name='forward', ms=1000),
        ]
    steps += [act('look', dx=_look_units(card, 180)), act('hold_control', name='forward', ms=1500)]
    budget = card.budget_ms('stuck') or 60_000
    return timeout(budget, seq('unstuck_ladder', *steps))


def _explore_forward(card) -> dict:
    """목표가 없을 때의 기본 진행: 앞으로 걷다가 조금씩 방향을 바꾼다."""
    turn = _look_units(card, 35)
    return timeout(20_000, seq(
        'explore_forward_steps',
        act('hold_control', name='forward', ms=2500),
        act('look', dx=turn),
        act('hold_control', name='forward', ms=2500),
        act('look', dx=-2 * turn),
        act('hold_control', name='forward', ms=2500),
        act('look', dx=turn),
    ))


def _explore_roam(card) -> dict:
    """앞으로 걷다가 앞이 막히면(bb.blocked) 바로 방향을 바꾼다. 벽을 계속 밀지 않는다."""
    return timeout(20_000, {'type': 'ReactiveFallback', 'name': 'explore_roam', 'children': [
        guard('bump_turn', cond('bb_true', path='blocked'), act('turn_away', min_deg=50, max_deg=130)),
        act('hold_control', name='forward', ms=3000),
    ]})


def _follow_route(card) -> dict:
    """미니맵 경로를 따라 걷는다. 앞이 막히면(bb.blocked) ROUTE_DETOUR_MS 동안 explore_roam으로 돌아가고 다시 경로를 본다.

    미니맵 경로는 벽을 모른다. 경로 쪽이 벽이면 잎이 같은 벽으로 계속 걷고, 막힘 사다리는 뒤로 한 걸음에 풀려
    첫 단계만 되풀이한다(12-04 실측). 돌아가는 동안에는 경로를 보지 않고(Sequence가 이어 간다), 또 막히면
    explore_roam이 다시 방향을 튼다. 1.5초 직진으로는 같은 구석을 벗어나지 못했다(12-04 실행 151534).
    카드 perception.minimap_route.detour가 있으면 돌아가기를 잎(follow_minimap_route)이 맡는다(벽을 한쪽으로 끼고 돈다).
    카드에 minimap_route.threat가 있으면 잎이 멈춤·지켜보기 동안 RUNNING을 내므로 Timeout에 hold_ms(와 watch가 있으면 max_ms)를 더한다
    (51차에서 R7 멈춤이 서브트리 진입 25.0초에 잘렸다)."""
    spec = card.minimap_route() or {}
    limit = 25_000
    threat = spec.get('threat')
    if threat:
        limit += threat['hold_ms'] + (threat['watch']['max_ms'] if threat.get('watch') else 0)
    if spec.get('detour'):
        return timeout(limit, {'type': 'ReactiveFallback', 'name': 'follow_route', 'children': [
            act('follow_minimap_route', ms=20_000),
        ]})
    return timeout(limit, {'type': 'ReactiveFallback', 'name': 'follow_route', 'children': [
        seq('route_detour', cond('bb_true', path='blocked'),
            timeout(ROUTE_DETOUR_MS, {'type': 'Repeat', 'child': subtree('explore_roam')})),
        act('follow_minimap_route', ms=20_000),
    ]})


def core_library(card) -> dict[str, dict]:
    """게임과 무관한 서브트리. 게임 카드의 조작과 예산으로 만든다."""
    menu_budget = card.budget_ms('menu') or 10_000
    dead_budget = card.budget_ms('dead') or 60_000
    return {
        'recover_loading': act('noop'),
        'recover_cutscene': fallback('cutscene', cooldown(CUTSCENE_SKIP_EVERY_MS, act('control', name='skip')), act('noop')),
        # build_root가 카드에 skip 조작이 있으면 recover_cutscene 대신 쓴다: 정해진 횟수만 누르고 끝난다
        # 틱 반올림으로 기다림마다 한 틱쯤 늦을 수 있어 5초 여유를 둔다
        'cutscene_skip_tries': timeout(CUTSCENE_SKIP_TRIES * CUTSCENE_SKIP_EVERY_MS + 5000, seq(
            'cutscene_skip_tries',
            *(seq(f'skip_{i + 1}', {'type': 'Succeeder', 'child': act('control', name='skip')},
                  act('wait', ms=CUTSCENE_SKIP_EVERY_MS))
              for i in range(CUTSCENE_SKIP_TRIES)))),
        'recover_dialog': fallback(
            'dialog',
            cooldown(1200, act('control', name='advance')),
            cooldown(1200, act('control', name='interact')),
            act('noop')),
        'recover_menu': fallback(
            'menu',
            timeout(menu_budget, act('follow_path', cls='gameplay')),
            # menu_back 뒤에는 화면이 바뀐 것을 읽을 때까지 기다린다. 바로 follow_path로 돌아가면 같은 키(Esc)를
            # 0.1초 간격으로 두 번 눌러, 닫은 메뉴를 다시 연다
            seq('menu_back_if_confident',
                {'type': 'Inverter', 'child': cond('bb_lt', path='belief.confidence', value=MENU_BACK_MIN_CONFIDENCE)},
                cooldown(2000, timeout(MENU_BACK_SETTLE_MS + 1000, seq(
                    'menu_back_settle', act('control', name='menu_back'), act('wait', ms=MENU_BACK_SETTLE_MS))))),
            act('noop')),
        'recover_dead': fallback(
            'dead', timeout(dead_budget, act('follow_path', cls='gameplay')), act('noop')),
        # 첫 관측 전의 unknown이나 잠깐의 unknown에는 묻지 않는다. 1초 넘게 모를 때만 SLM에 묻는다.
        'recover_unknown': fallback(
            'unknown',
            seq('ask_when_really_unknown',
                cond('bb_gt', path='belief.version', value=0),
                cond('belief_held_longer_than', ms=1000),
                cooldown(10_000, act('ask_slm', kind='classify_screen'))),
            act('noop')),
        'recover_forbidden': fallback(
            'forbidden',
            timeout(10_000, act('follow_path', cls='gameplay')),
            cooldown(1500, act('control', name='menu_back')),
            act('noop')),
        'unstuck': _unstuck(card),
        'explore_forward': _explore_forward(card),
        'explore_roam': _explore_roam(card),
        # 지도에서 안 가 본 방향을 먼저 간다(카드의 map.explorer가 visual이면 화면으로 본 열린 쪽을 간다).
        # 지도가 없거나 두 번 연달아 실패하면 explore_roam을 한 번 돈다
        'explore_map': timeout(20_000, fallback(
            'explore_map', act('explore_visual' if card.explorer() == 'visual' else 'explore_unvisited', ms=15_000),
            subtree('explore_roam'))),
        'follow_route': _follow_route(card),
        'explore_frontier': _explore_frontier(card),
        'subgoal_commit': _subgoal_commit(card),
        'wait_idle': act('noop'),
    }


def _explore_frontier(card) -> dict:
    """범용 시각 위상 프론티어 탐색 서브트리(agent.runtime.topo_leaves)."""
    from agent.runtime.topo_leaves import topo_subtree
    return topo_subtree(card)


def _subgoal_commit(card) -> dict:
    """범용 v4 시각 서브목표 커밋 서브트리(agent.runtime.subgoal_leaves)."""
    from agent.runtime.subgoal_leaves import subgoal_subtree
    return subgoal_subtree(card)


# ---------------------------------------------------------------- 루트

def default_subtree(card, cls: str, library: Mapping[str, dict]) -> str:
    """상태 부류의 기본 행동 서브트리 이름. 카드가 정한 이름이 라이브러리에 있으면 그것을 쓴다."""
    name = card.default_action(cls)
    if name and name in library:
        return name
    if cls == 'gameplay':
        return 'explore_forward'
    return f'recover_{cls}' if f'recover_{cls}' in library else 'wait_idle'


def missing_defaults(card, library: Mapping[str, dict]) -> list[str]:
    """카드가 기본 행동으로 지정했지만 라이브러리에 없는 서브트리 이름."""
    out = []
    for cls in STATE_CLASSES:
        name = card.default_action(cls)
        if name and name not in library:
            out.append(f'{cls}: {name}')
    return out


def build_root(card, library: Mapping[str, dict], probe_branch: Optional[dict] = None,
               task_subtrees: Optional[Mapping[str, str]] = None,
               subgoal: Optional[bool] = None) -> dict:
    """루트 트리 스펙. task_subtrees는 세션 목표(bb.goal.type) → 서브트리 이름.
    카드에 mission.retreat.breakaway가 있으면 stuck 가지는 돌파가 켜져 있는 동안 서지 않는다(mission_breakaway.stuck_outside_breakaway)."""
    from agent.runtime.mission_breakaway import breakaway_enabled   # mission_breakaway의 가져오기 사슬이 크다: 늦게 가져온다
    stuck = cond('stuck_outside_breakaway') if breakaway_enabled(card) else cond('bb_true', path='stuck')
    children = [
        guard('safety_stop', cond('actuator_stopped'), act('noop')),
        guard('blind', cond('frame_stale', ms=200), act('release_all')),
        guard('forbidden', cond('bb_true', path='forbidden'), subtree('recover_forbidden')),
    ]
    from agent.runtime.subgoal_leaves import subgoal_enabled
    use_subgoal = subgoal_enabled() if subgoal is None else bool(subgoal)
    for cls in RECOVER_CLASSES:
        children.append(guard(f'recover_{cls}_branch', cond('state_class_is', cls=cls),
                              _recover_body(card, cls, library, use_subgoal=use_subgoal)))
    children.append(guard('stuck', stuck, subtree('unstuck')))
    from agent.runtime.servo_leaves import servo_branch
    s_branch = servo_branch(card)
    if s_branch is not None:
        children.append(s_branch)
    if probe_branch is not None:
        children.append(probe_branch)
    children.append(guard('plan', cond('bb_true', path='plan'), timeout(PLAN_TIMEOUT_MS, act('run_plan'))))
    for objective_type, name in (task_subtrees or {}).items():
        children.append(guard(f'task_{objective_type}',
                              cond('bb_equals', path='goal.type', value=objective_type),
                              subtree(name)))
    if use_subgoal and 'subgoal_commit' in library:
        children.append(guard('subgoal_commit', cond('subgoal_active'), subtree('subgoal_commit')))
    else:
        topo_fn = getattr(card, 'topo_nav', None)
        if callable(topo_fn) and topo_fn() is not None and 'explore_frontier' in library:
            children.append(guard('topo_loop_escape', cond('topo_looping'), subtree('explore_frontier')))
    if card.minimap_route() is not None:
        children.append(guard('route', cond('bb_true', path='obs.signals.route_visible'), subtree('follow_route')))
    children.append(subtree(default_subtree(card, 'gameplay', library)))
    return {'type': 'ReactiveFallback', 'name': 'root', 'children': children}


def _recover_body(card, cls: str, library: Mapping[str, dict], *, use_subgoal: bool = False) -> dict:
    """부류의 복귀 가지 몸통. cutscene이고 기본 행동이 recover_cutscene이며 카드에 skip 조작(키가 있는)이 있으면 안전망을 둔다:
    skip을 CUTSCENE_SKIP_TRIES번 눌러도 믿음이 cutscene이면(가지가 halt되지 않았으면) cutscene_skip_ineffective를 내고
    CUTSCENE_HANDOVER_MS 동안 explore_forward(시간마다 ±35° 시점 돌리기)와 unstuck(뒤로·60°·점프·옆걸음·180°)을 번갈아 돈다.
    루트의 gameplay 가지는 쓰지 않는다: 끼임·막힘·안내·전투 판정은 gameplay 믿음일 때만 돌고, 경로 가지는 cutscene이면
    route_visible이 거짓이라(카드 cutscene 규칙) 넘김 동안 앞으로만 걸어 벽을 밀었다. 시간이 다 되면 가지가 실패하고
    다음 틱에 건너뛰기부터 다시 한다. 믿음이 바뀌면 가지가 halt되어 처음부터다. 다른 부류(메뉴·금지 포함)는 그대로다."""
    name = default_subtree(card, cls, library)
    if cls == 'dialog' and use_subgoal:
        return fallback(
            'dialog_or_disengage',
            guard('dialog_away_route', cond('bb_true', path='talk_hold.disengage'),
                  fallback('dialog_disengage_hold',
                           cooldown(600, timeout(2000, seq('dialog_turn_out',
                                                           act('turn_away', min_deg=135, max_deg=180),
                                                           act('hold_control', name='back', ms=400)))),
                           act('noop'))),
            subtree(name),
        )
    skip = card.control('skip')
    if cls != 'cutscene' or name != 'recover_cutscene' or not (skip and skip.get('key')):
        return subtree(name)
    return seq('cutscene_skip_then_play',
               subtree('cutscene_skip_tries'),
               act('emit', kind='cutscene_skip_ineffective',
                   data={'skips': CUTSCENE_SKIP_TRIES, 'handover_ms': CUTSCENE_HANDOVER_MS}),
               timeout(CUTSCENE_HANDOVER_MS, {'type': 'Repeat', 'child': seq(
                   'cutscene_handover_walk', subtree('explore_forward'), subtree('unstuck'))}))
