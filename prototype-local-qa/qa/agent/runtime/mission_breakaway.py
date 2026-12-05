"""죽음 반복 적응: 같은 목표에서 전투 뒤 사망이 이어지면 다음 전투부터 '빠져나가기'를 한다(카드 mission.retreat.breakaway).

  감시자  DeathStreak(틱 스레드, bb['breakaway']를 쓴다)
  조건    breakaway_ready
  행동    combat_breakaway(지속형)

왜 있나(12-05 Head G): 32차 20261205-103036은 목표 'Enter the mall.' 하나에서 상가 뒤 하역장 전투로 25번 죽었다(처치 0).
전투 시작 → 8~21초 뒤 사망 → 약 2초 recover_dead → 다시 걸어가 45~90초 뒤 같은 전투. QA 도구가 60초짜리 죽음 고리에
30분을 쓰지 않게, 같은 목표에서 전투 뒤 사망이 deaths번 잇따르면 다음 전투부터 전투 신호가 켜질 때 180도 돌아 온 쪽으로
run_ms 달리고 다시 돌아서지 않는다. 그 뒤(같은 전투의 나머지)는 기존 가지(교전·물러나기·서기)가 맡는다.
근거는 화면뿐이다(노트 main-mission-mall-fight-1205.md): 32차 사망 직전 23장 중 9장이 근접 난투, 8장이 화면 밖 피격이다.
사람 근거는 없다(사람 녹화 20261204-000857에 이 구간이 없다).

DeathStreak 규칙(읽는 것: snap['belief'].state_class, bb.combat_since_ns(MissionMonitor), bb.objective.text):
- 전투 뒤 사망: belief 부류가 dead로 바뀐 틱에 전투 신호가 켜져 있거나 꺼진 지 death_ms 안이면 그 전투를 '진 전투'로 센다
  (전투마다 한 번). 32차는 combat_end가 사망(dead)보다 1.3~1.7초 앞섰다.
- 이긴 전투: 전투가 끝나고 death_ms가 지나도록 죽지 않았으면 연속 수를 0으로 한다(켜진 빠져나가기는 그대로 둔다).
- 켜짐: 연속 수가 deaths에 닿으면 bb.breakaway.active를 켠다(breakaway_on{deaths, objective}). 사건 combat_death{n, objective}.
- 풀림(breakaway_off{reason}): 목표가 바뀜(objective: bb.objective.id가 바뀜, 잘린 읽기를 온전한 글로 고친 것은 같은 id),
  마지막 전투 신호 뒤 reset_ms(quiet). 연속 수도 0이 된다. 전투가 아닌 사망(불 등)은 세지도 끊지도 않는다.
  목표를 못 읽는 동안(None·빈 문구)은 바뀐 것으로 보지 않는다. 32차 사망 뒤 다음 전투까지는 45~90초라 120초 안이다.
쓰는 것: bb['breakaway'] {'active': bool, 'deaths': int, 'objective': str|None}
카드에 mission.retreat만 있고 breakaway 절이 없으면 combat_death만 내고 켜지 않는다(12-05 Head: 35차 20261205-114609 생존 0으로
사이버펑크 카드에서 절을 뺐다. 같은 목표 사망 반복 판정은 main-detect가 이 사건을 쓴다).
35차 결과: 6번 모두 halted. 2번은 combat_end, 2번은 stuck 회복(벽·밴), 2번(155.8·266.7초)은 frame_age 120~155 ms 틱에서
task_mission이 한 틱 FAILURE였다(지각 깜빡임 추정, 2 Hz 기록이라 확정 못 함). 적이 양쪽이라 180도로 등지지 못했다.

빠져나가기(breakaway_ready → combat_breakaway):
- 조건: bb.breakaway.active이고 전투 중(신호 combat True, 게임 화면)이고 이 전투에서 아직 안 했거나(프레임 신선) 도는 중이다.
- 행동: 180도 돌기 → run_ms 동안 forward + sprint(누름 갱신) → 끝(done, SUCCESS). 돌아서지 않는다. 전투마다 한 번.
  전투 신호가 꺼지거나 게임 화면이 아니면 끝(combat_off), 입력 거절이면 끝(refused), 앞 가지가 이기면 halted.
  사건 breakaway_start{n: 켜진 뒤 몇 번째 빠져나가기}, breakaway_end{reason, ms}.
- 무기 꺼내기·회복 가지보다 뒤, 교전 가지보다 앞이다: 달리는 동안 해골이 보여도 서서 쏘지 않는다. 회복 탭은 그대로 나간다.
- 끝난 뒤 같은 전투에서는 물러나기(retreat_ready)가 거짓이다: 적이 등 뒤라 해골이 안 보여 물러나기가 돌면 180도 돌아 적 쪽으로
  3.5초씩 달려 빠져나간 거리를 되돌린다(12-05 reviewer). 해골이 보이면 교전, 아니면 제자리 서기(combat_on)다.
블랙보드(이 잎들만 쓴다): bb['combat_breakaway'] {'episode': int, 'done': bool, 'running': bool, 'n': int}.
한계: 몰 입구가 같은 적 무리 뒤라 살아도 목표가 나아가지 않을 수 있다. 근접형 적이 따라오는지, 카드 sprint 'shift'(LShift,
게임 설정 sprintToggle)가 누름 갱신 동안 질주를 유지하는지는 재지 않았다. 180도는 지금 바라보는 쪽 기준이다(물러나기와 같다).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from agent.contracts import Emit, Intent, Status
from agent.runtime.leaves import _key, _send_look, look_units
from agent.runtime.mission_combat import _can_fire, _finite, _frame_fresh
from agent.runtime.mission_crouch import stand_before_move
from agent.runtime.mission_retreat import LEASE_MS, TURN_DEG, _episode, _spec

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

SRC = 'mission'
BREAKAWAY_DEATHS = 2
BREAKAWAY_RUN_MS = 10_000
BREAKAWAY_RESET_MS = 120_000
BREAKAWAY_DEATH_MS = 15_000


def _card_spec(card) -> Optional[dict]:
    mission = card.mission() if hasattr(card, 'mission') else None
    retreat = mission.get('retreat') if isinstance(mission, dict) else None
    spec = retreat.get('breakaway') if isinstance(retreat, dict) else None
    return spec if isinstance(spec, dict) else None


def breakaway_enabled(card) -> bool:
    """카드에 mission.retreat.breakaway가 있다."""
    return _card_spec(card) is not None


def death_streak_enabled(card) -> bool:
    """카드에 mission.retreat이나 mission.stealth가 있다: breakaway 절이 없어도 DeathStreak가 combat_death 사건을 낸다(켜기만 안 한다).
    stealth(StealthMode)는 DeathStreak가 쓰는 bb.breakaway.deaths를 읽는다."""
    mission = card.mission() if hasattr(card, 'mission') else None
    return isinstance(mission, dict) and (isinstance(mission.get('retreat'), dict) or isinstance(mission.get('stealth'), dict))


class DeathStreak:
    def __init__(self, card, emit: Emit) -> None:
        p = _card_spec(card) or {}
        self._switch = _card_spec(card) is not None   # 없으면 combat_death만 내고 bb.breakaway를 켜지 않는다
        self._need = int(p.get('deaths', BREAKAWAY_DEATHS))
        self._reset_ns = int(p.get('reset_ms', BREAKAWAY_RESET_MS) * 1e6)
        self._death_ns = int(p.get('death_ms', BREAKAWAY_DEATH_MS) * 1e6)
        self._emit = emit
        self._objective: Optional[str] = None
        self._key: Optional[str] = None             # bb.objective.id(없으면 글)
        self._streak = 0
        self._active = False
        self._episode: Optional[int] = None         # 지금이나 마지막 전투(combat_since_ns)
        self._settled: Optional[int] = None         # 진 전투·이긴 전투로 이미 센 전투
        self._last_combat_ns: Optional[int] = None
        self._prev_cls: Optional[str] = None
        self._deaths_total = 0
        self._ons = 0
        self._offs: dict = {}

    def _off(self, reason: str) -> None:
        if self._active:
            self._offs[reason] = self._offs.get(reason, 0) + 1
            self._emit(SRC, 'breakaway_off', {'reason': reason, 'deaths': self._streak})
        self._active = False
        self._streak = 0

    def update(self, snap: Mapping[str, Any], now_ns: int, bb) -> None:
        cls = getattr(snap.get('belief'), 'state_class', None)
        obj = bb.get('objective')
        text = obj.get('text') if isinstance(obj, dict) else None
        key = obj.get('id') or text if isinstance(obj, dict) else None   # 같은 목표의 잘린 읽기가 온전한 글로 바뀌어도 id는 같다
        since = bb.get('combat_since_ns')
        if _finite(since):
            self._episode = int(since)
            self._last_combat_ns = now_ns
        if isinstance(text, str) and text.strip():
            if self._key is not None and key != self._key:
                self._off('objective')
            self._key = key
            self._objective = text
        died = cls == 'dead' and self._prev_cls != 'dead'
        self._prev_cls = cls
        recent = self._last_combat_ns is not None and now_ns - self._last_combat_ns <= self._death_ns
        if died and self._episode is not None and self._settled != self._episode and recent:
            self._settled = self._episode
            self._streak += 1
            self._deaths_total += 1
            self._emit(SRC, 'combat_death', {'n': self._streak, 'objective': self._objective})
            if self._switch and not self._active and self._streak >= self._need:
                self._active = True
                self._ons += 1
                self._emit(SRC, 'breakaway_on', {'deaths': self._streak, 'objective': self._objective})
        elif (not _finite(since) and self._episode is not None and self._settled != self._episode and not recent):
            self._settled = self._episode                # 끝나고 death_ms 동안 죽지 않았다: 이긴 전투
            if not self._active:
                self._streak = 0
        if ((self._active or self._streak) and self._last_combat_ns is not None
                and now_ns - self._last_combat_ns >= self._reset_ns):
            self._off('quiet')
        bb.set('breakaway', {'active': self._active, 'deaths': self._streak, 'objective': self._objective})

    def stats(self) -> dict:
        return {'deaths': self._deaths_total, 'ons': self._ons, 'offs': dict(self._offs), 'active': self._active}


def _run_ms(ctx) -> Optional[float]:
    spec = _spec(ctx)
    ba = spec.get('breakaway') if spec is not None else None
    return float(ba.get('run_ms', BREAKAWAY_RUN_MS)) if isinstance(ba, dict) else None


def _state(ctx, episode: int) -> dict:
    state = ctx.bb.get('combat_breakaway')
    if not isinstance(state, dict) or state.get('episode') != episode:
        n = state.get('n', 0) if isinstance(state, dict) else 0
        state = {'episode': episode, 'done': False, 'running': False, 'n': n}
    return dict(state)


def breakaway_ready(ctx) -> bool:
    """bb.breakaway.active이고 전투 중(combat True, 게임 화면)이고, 이 전투의 빠져나가기가 도는 중이거나 아직 안 했다(프레임 신선)."""
    episode = _episode(ctx)
    if _run_ms(ctx) is None or episode is None or not _can_fire(ctx):
        return False
    flag = ctx.bb.get('breakaway')
    if not (isinstance(flag, dict) and flag.get('active') is True):
        return False
    state = _state(ctx, episode)
    return bool(state['running']) or (not state['done'] and _frame_fresh(ctx))


class CombatBreakaway:
    """180도 돌기 → run_ms 동안 forward + sprint → 끝. 돌아서지 않는다. 지속형이다(모듈 설명)."""

    def __init__(self) -> None:
        self._active = False
        self._result = FAILURE
        self._keys: list = []

    def start(self, ctx) -> None:
        self._active = False
        self._result = FAILURE
        run_ms, episode = _run_ms(ctx), _episode(ctx)
        keys = [_key(ctx, 'forward'), _key(ctx, 'sprint')]
        if run_ms is None or episode is None or keys[0] is None:
            return
        state = _state(ctx, episode)
        state['done'] = True                              # 거절·halt돼도 이 전투에서 다시 하지 않는다
        state['running'] = True
        state['n'] += 1
        ctx.bb.set('combat_breakaway', state)
        self._episode = episode
        self._run_ms = run_ms
        self._keys = [k for k in keys if k]
        self._t0 = ctx.now_ns
        self._phase = 'turn'
        self._phase_t0 = ctx.now_ns
        self._active = True
        ctx.emit('bt', 'breakaway_start', {'n': state['n']})
        stand_before_move(ctx)                             # 웅크렸으면 첫 이동 키보다 먼저 일어선다(U8a)

    def tick(self, ctx) -> Status:
        if not self._active:
            return self._result
        if not _can_fire(ctx):
            return self._finish(ctx, 'combat_off', FAILURE)
        if self._phase == 'turn':
            if not _send_look(ctx, look_units(ctx.services.get('card'), TURN_DEG)):
                return self._finish(ctx, 'refused', FAILURE)
            self._phase = 'run'
            self._phase_t0 = ctx.now_ns
            return RUNNING
        elapsed = (ctx.now_ns - self._phase_t0) / 1e6
        if elapsed >= self._run_ms:
            return self._finish(ctx, 'done', SUCCESS)
        lease = max(1, min(LEASE_MS, int(self._run_ms - elapsed)))
        for key in self._keys:
            if not ctx.actuator.send(Intent('hold', key=key, ms=lease, tag='breakaway')):
                return self._finish(ctx, 'refused', FAILURE)
        return RUNNING

    def halt(self, ctx) -> None:
        if self._active:
            self._finish(ctx, 'halted', FAILURE)

    def _finish(self, ctx, reason: str, status: Status) -> Status:
        self._active = False
        self._result = status
        for key in self._keys:
            ctx.actuator.send(Intent('release', key=key, tag='breakaway'))
        state = _state(ctx, self._episode)
        state['running'] = False
        ctx.bb.set('combat_breakaway', state)
        ctx.emit('bt', 'breakaway_end', {'reason': reason, 'ms': int((ctx.now_ns - self._t0) / 1e6)})
        return status


def breakaway_ms(spec: dict) -> float:
    """빠져나가기 한 번을 감싸는 Timeout: run_ms + 돌기·끝 틱 여유 1초."""
    ba = spec.get('breakaway') or {}
    return float(ba.get('run_ms', BREAKAWAY_RUN_MS)) + 1000


def register_breakaway_leaves(registry: Any) -> None:
    registry.register_condition('breakaway_ready', breakaway_ready)
    registry.register_action('combat_breakaway', CombatBreakaway)
