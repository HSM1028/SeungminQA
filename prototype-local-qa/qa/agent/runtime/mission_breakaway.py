"""전투 중 '경로 쪽 돌파'(카드 mission.retreat.breakaway)와 같은 목표에서 전투 뒤 사망을 세는 감시자.

  감시자  DeathStreak(틱 스레드, bb['breakaway']를 쓴다)
  조건    breakaway_ready, stuck_outside_breakaway(루트 stuck 가지)
  행동    combat_breakaway(지속형)

왜 있나: 12-05 32차 20261205-103036은 목표 'Enter the mall.' 하나에서 상가 뒤 하역장 전투로 25번 죽었다(처치 0).
앞선 방식(180도 돌아 10초 질주)은 35차 20261205-114609에서 6번 모두 halted·생존 0이라 카드에서 껐고 지웠다(적이 양쪽이라
등지지 못했고 턱·밴에 막혔다). R14: 54·62차의 진전은 전투에서 풀린 뒤 경로를 따라갈 때 났다. 그래서 전투 중에도 미니맵 경로 쪽으로
돌파한다(R15).

DeathStreak 규칙(읽는 것: snap['belief'].state_class, bb.combat_since_ns(MissionMonitor), bb.objective.text):
- 전투 뒤 사망: belief 부류가 dead로 바뀐 틱에 전투 신호가 켜져 있거나 꺼진 지 death_ms 안이면 그 전투를 '진 전투'로 센다
  (전투마다 한 번). 32차는 combat_end가 사망(dead)보다 1.3~1.7초 앞섰다.
- 이긴 전투: 전투가 끝나고 death_ms가 지나도록 죽지 않았으면 연속 수를 0으로 한다(켜진 표시는 그대로 둔다).
- 켜짐: 카드 절에 deaths 키가 있고 연속 수가 deaths에 닿으면 bb.breakaway.active를 켠다(breakaway_on{deaths, objective}).
  사건 combat_death{n, objective}. 절이 없거나 deaths 키가 없으면 combat_death만 낸다(연속 수 bb.breakaway.deaths는 늘 쓴다).
- 풀림(breakaway_off{reason}): 목표가 바뀜(objective: bb.objective.id가 바뀜, 잘린 읽기를 온전한 글로 고친 것은 같은 id),
  마지막 전투 신호 뒤 reset_ms(quiet). 연속 수도 0이 된다. 전투가 아닌 사망(불 등)은 세지도 끊지도 않는다.
  목표를 못 읽는 동안(None·빈 문구)은 바뀐 것으로 보지 않는다. 32차 사망 뒤 다음 전투까지는 45~90초라 120초 안이다.
- 목표 단위 누적 수(objective_deaths): 같은 목표에서 센 진 전투 수. 목표가 바뀌면 0이고 이긴 전투·quiet로는 지우지 않는다(돌파의 death 까닭).
쓰는 것: bb['breakaway'] {'active': bool, 'deaths': int(연속 수), 'objective': str|None, 'objective_deaths': int}

돌파 조건(breakaway_ready, 값은 BREAKAWAY_DEFAULTS이고 카드 절이 덮는다. 타입이 틀리면 기본값):
- 도는 중이면 전투 중(신호 combat True, 게임 화면)이기만 하면 참이다.
- 새로 시작은 모두 참일 때: 전투 유지 중(combat_on), 프레임 신선, 체력 죽음 아님, 목표 확정 거리(objective_dist.stable_m) <= near_m이고
  dist_fresh_ms 안, route_visible이고 route_bearing이 수, 그리고 까닭(why) 하나가 그 까닭의 상한·간격 안이다. 간격은 어느 까닭이든 앞
  돌파가 끝난 시각부터 잰다(전투 신호가 깜박여 새 전투가 돼도 끝 시각을 이어받는다).
  * close(카드 절에 close_m이 있을 때만. 목표 확정 거리 <= close_m이고 |route_bearing| <= close_deg(기본 60)면 피격·사망·갈매기표 없이
    바로. 가장 먼저 본다): 이 전투의 close 돌파가 close_max(기본 3)번 미만이고 간격이 close_gap_ms(기본 3000) 이상. max_per_combat·gap_ms에
    막히지 않고 그 수에 들지도 않는다. 앞 돌파 끝에서 gap_ms 안에 새로 잡힌 전투(신호 깜박임)는 close 돌파 수를 이어받는다(깜박임마다
    close_max가 다시 차면 close_gap_ms 간격으로 끝없이 되풀이된다). gap_ms 이상 지난 새 전투는 새로 센다.
  * hp(hp_window_ms 안에 서로 다른 bb.hit_ns가 hp_hits개) | death(bb.breakaway.objective_deaths >= min_deaths) |
    chevron(해골 없이 갈매기표가 chevron_ms 이어짐. enemy_seen, 시작보다 새 bb.aim_good_ns·bb.hit_ns, 갈매기표가 chevron_gap_ms
    넘게 안 보임이면 다시 센다): 이 전투의 close가 아닌 돌파가 max_per_combat번 미만이고 간격이 gap_ms(20초) 이상. close 거리 안에서 close
    상한이 다했어도 이 까닭이 있고 이 상한이 남았으면 그 까닭으로 시작한다(why는 실제로 쓴 상한의 까닭).
  피격·갈매기표 기록은 전투마다 새로이고 앞 돌파 끝 뒤부터 센다.
  65차 20261206-005108은 15 -> 10 m까지 간 직후 전투가 시작되자 물러나기가 180도 돌아 나와 죽었다(close의 까닭).
  71차 20261206-020737은 돌파 2번을 다 써 83.8초에 목표 10 m 틈 안(경로 +27도)에서 못 켜졌고 85.1초 피격 돌기(-178도)가 돌려세워
  죽었다(close 전용 상한·간격).

돌파(combat_breakaway): 새 관측마다 경로 조향(route_leaves.RouteSteer)으로 돌고, 경로가 앞이면 forward + sprint를 누른다(뒤면 먼저
돈다). 경로가 안 보이는 동안은 돌지 않고 마지막 걷기를 이어간다. 깊이 motion_stalled가 stall_ms 이상이면(걷기 시작·점프·옆걸음 끝에서
stall_rearm_ms 뒤) 먼저 달리기 키를 누른 채 점프(카드 controls.jump를 tap, ms는 카드 jump ms)하고, 그 뒤에도 막히면 strafe_ms
옆걸음(side_open 차가 mission_relocate.SIDE_MARGIN 이상이면 트인 쪽, 아니면 번갈아 왼쪽부터)을 한다.
옆걸음을 시작할 때 목표 확정 거리가 close_m 이하면(근거리) 길이는 close_strafes_ms(기본 800·1600·2400)에서 이 전투의 근거리 옆걸음 순번의
값(목록을 넘으면 마지막)이고 좌우를 엄격히 번갈아 한다(첫 쪽은 트인 쪽, 아니면 왼쪽. 그 뒤는 트임과 상관없이 직전 근거리 옆걸음의 반대).
순번과 직전 쪽은 같은 전투의 돌파 사이에 이어진다(앞 돌파 끝에서 gap_ms 안에 새로 잡힌 전투도 이어받는다). 71차 70~79초에는 목표 10 m 앞 기둥에서 0.8초 옆걸음을 번갈아 해 서로 상쇄됐고 왼쪽
몇 m의 틈에 닿지 못했다.
이후 점프와 옆걸음을 번갈아 하고, stall_rearm_ms 뒤 motion_stalled False(None 아님)가 stall_ms 이상 끊김 없이 이어지면(True나 None이 끼면 다시 센다. 새 점프·
옆걸음도 이 셈을 지운다) 다음 막힘은 다시 점프부터다: 시점 회전·점프 흔들림의 순간 False로 난간 앞에서 점프만 되풀이하지 않는다.
점프 키가 없으면 바로 옆걸음이다.
한 돌파의 막힘 대응(점프 + 옆걸음)은 stall_max번까지다(풀림이 보여도 지우지 않는다). 그 뒤 다시 막힘 판정이 서면 돌파를 끝낸다
(stalled). 67차 20261206-012037은 돌파 두 번이 옆걸음 5번씩 하고도 같은 난간 앞이라 목표 거리 60 m가 줄지 않았다.
사격 입력은 보내지 않는다.
끝(breakaway_end reason): done(run_ms, SUCCESS) | combat_off | dead | objective(목표 바뀜) | route_lost(lost_ms 넘게 안 보임) |
stalled(막힘 대응 상한 뒤 또 막힘) | refused(입력 거절) | halted. 끝날 때 누른 이동 키를 뗀다.
- 돌파가 켜져 있는 동안 루트의 stuck 가지(trees.build_root, 카드에 이 절이 있을 때)는 task_mission을 끊지 않는다: 막힘은 위의 점프·
  옆걸음이 맡는다(실게임 012037: breakaway_start 12.5초 뒤 bb.stuck이 서자 unstuck이 돌파를 halt했다). 돌파가 끝난 뒤에도 bb.stuck이
  참이면 unstuck이 돈다. 돌파 전에 이미 선 bb.stuck은 unstuck이 먼저 푼다.
- 무기 꺼내기·회복 가지보다 뒤, 교전 가지보다 앞이다: 달리는 동안 해골이 보여도 서서 쏘지 않는다. 회복 탭은 그대로 나간다.
- 돌파한 전투에서는 물러나기(retreat_ready)가 거짓이다(done): 돌아서 되돌아가지 않는다.
블랙보드(이 잎들만 쓴다): bb['combat_breakaway'] {'episode', 'done'(이 전투에서 한 번이라도 했다), 'running', 'n'(누적 횟수),
'count'(이 전투의 close가 아닌 돌파 수), 'close_count'(이 전투의 close 돌파 수), 'end_ns'(마지막 돌파 끝. n처럼 다음 전투가 이어받는다),
'hits', 'chevron_ns', 'chevron_last_ns', 'close_strafes'(이 전투의 근거리 옆걸음 수), 'close_side'(직전 근거리 옆걸음 쪽 'left'|'right'|None)}.
다음 전투의 기록은 end_ns에서 gap_ms 안에 만들면 close_count·close_strafes·close_side도 이어받고, 그 뒤면 0·0·None이다.
bb['breakthrough'](다른 잎과 합의한 모양, 루트 stuck 가지도 읽는다): 돌파가 시작되면 {'active': True, 'until_ns': 시작 +
(run_ms + 1000) ms}, 어느 까닭으로든 끝나면 {'active': False, 'until_ns': 끝난 시각}. active가 True이고 지금이 until_ns 전이면 켜져 있다.
한계: 실게임 미측정. 카드 sprint 'shift'(LShift, 게임 설정 sprintToggle)가 누름 갱신 동안 질주를 유지하는지는 재지 않았다.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Optional

from agent.contracts import Emit, Intent, Status
from agent.perception.depth import depth_cues, motion_cues
from agent.runtime.leaves import DEFAULT_TAP_MS, _key, _send_look, look_units
from agent.runtime.mission_combat import _can_fire, _finite, _frame_fresh, _hp_dead, _pos, _signals
from agent.runtime.mission_crouch import stand_before_move
from agent.runtime.mission_firehold import release_hold
from agent.runtime.mission_relocate import _open_side
from agent.runtime.mission_retreat import LEASE_MS, _body_yaw_deg, _episode, _spec, combat_on
from agent.runtime.route_leaves import TURN_DEADZONE_DEG, RouteSteer, _branches

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

SRC = 'mission'
TAG = 'breakaway'
BREAKAWAY_DEATHS = 2
BREAKAWAY_RUN_MS = 15_000
BREAKAWAY_RESET_MS = 120_000
BREAKAWAY_DEATH_MS = 15_000
BREAKAWAY_DEFAULTS = {'near_m': 80, 'dist_fresh_ms': 30_000, 'hp_hits': 2, 'hp_window_ms': 8000, 'min_deaths': 1,
                      'chevron_ms': 20_000, 'chevron_gap_ms': 5000, 'run_ms': BREAKAWAY_RUN_MS, 'max_per_combat': 2,
                      'gap_ms': 20_000, 'lost_ms': 3000, 'stall_ms': 1000, 'strafe_ms': 800, 'stall_rearm_ms': 1500,
                      'close_deg': 60, 'stall_max': 4, 'close_max': 3, 'close_gap_ms': 3000}
_COUNTS = ('hp_hits', 'min_deaths', 'max_per_combat', 'stall_max', 'close_max')   # 1 이상 정수. 나머지는 양수
CLOSE_STRAFES_MS = (800, 1600, 2400)                  # 카드 close_strafes_ms의 기본값: 근거리 옆걸음의 순번별 길이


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
        self._switch = 'deaths' in p                  # 없으면 combat_death만 내고 bb.breakaway.active를 켜지 않는다
        self._need = int(p.get('deaths', BREAKAWAY_DEATHS))
        self._reset_ns = int(p.get('reset_ms', BREAKAWAY_RESET_MS) * 1e6)
        self._death_ns = int(p.get('death_ms', BREAKAWAY_DEATH_MS) * 1e6)
        self._emit = emit
        self._objective: Optional[str] = None
        self._key: Optional[str] = None             # bb.objective.id(없으면 글)
        self._streak = 0
        self._objective_deaths = 0                  # 같은 목표의 진 전투 누적(이긴 전투·quiet로는 지우지 않는다)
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
                self._objective_deaths = 0
            self._key = key
            self._objective = text
        died = cls == 'dead' and self._prev_cls != 'dead'
        self._prev_cls = cls
        recent = self._last_combat_ns is not None and now_ns - self._last_combat_ns <= self._death_ns
        if died and self._episode is not None and self._settled != self._episode and recent:
            self._settled = self._episode
            self._streak += 1
            self._objective_deaths += 1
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
        bb.set('breakaway', {'active': self._active, 'deaths': self._streak, 'objective': self._objective,
                             'objective_deaths': self._objective_deaths})

    def stats(self) -> dict:
        return {'deaths': self._deaths_total, 'ons': self._ons, 'offs': dict(self._offs), 'active': self._active}


# ---------------------------------------------------------------- 돌파 조건

def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _values(section: Any) -> dict:
    """카드 breakaway 절의 값. 빠졌거나 타입이 틀리면(횟수는 1 이상 정수, close_strafes_ms는 비어 있지 않은 양수 목록, 나머지는 양수) 기본값.
    close_m은 기본값이 없다(없으면 None)."""
    section = section if isinstance(section, dict) else {}
    out: dict = {}
    for name, default in BREAKAWAY_DEFAULTS.items():
        if name in _COUNTS:
            v = section.get(name)
            out[name] = v if _is_int(v) and v >= 1 else default
        else:
            out[name] = _pos(section, name, default)
    close = section.get('close_m')
    out['close_m'] = float(close) if _finite(close) and close > 0 else None
    steps = section.get('close_strafes_ms')
    good = isinstance(steps, list) and steps and all(_finite(v) and v > 0 for v in steps)
    out['close_strafes_ms'] = tuple(steps) if good else CLOSE_STRAFES_MS
    return out


def _config_values(ctx) -> Optional[dict]:
    spec = _spec(ctx)
    section = spec.get('breakaway') if spec is not None else None
    if not isinstance(section, dict):
        return None
    out = _values(section)
    card = ctx.services.get('card') if isinstance(getattr(ctx, 'services', None), Mapping) else None
    mission_fn = getattr(card, 'mission', None)
    mission = mission_fn() if callable(mission_fn) else None
    combat = mission.get('combat') if isinstance(mission, dict) else None
    svcs = getattr(ctx, 'services', None)
    use_rfx = isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None
    rfx = combat.get('reflex') if (use_rfx and isinstance(combat, dict) and isinstance(combat.get('reflex'), dict)) else None
    if rfx is not None:
        if _finite(rfx.get('breakaway_run_ms')) and float(rfx['breakaway_run_ms']) > 0:
            out['run_ms'] = float(rfx['breakaway_run_ms'])
        if _is_int(rfx.get('breakaway_hp_hits')) and rfx['breakaway_hp_hits'] >= 1:
            out['hp_hits'] = int(rfx['breakaway_hp_hits'])
        if _is_int(rfx.get('breakaway_stall_max')) and rfx['breakaway_stall_max'] >= 1:
            out['stall_max'] = int(rfx['breakaway_stall_max'])
    return out


def _state(ctx, episode: int) -> dict:
    """지금 전투의 기록. 다른 전투의 기록이면 누적 횟수(n)와 마지막 돌파 끝(end_ns)을 이어받아 새로 시작한다. 그 끝이 지금부터 gap_ms
    안이면(전투 신호 깜박임) close 돌파 수와 근거리 옆걸음 순번·쪽(close_count, close_strafes, close_side)도 이어받는다."""
    stored = ctx.bb.get('combat_breakaway')
    stored = stored if isinstance(stored, dict) else {}
    end = stored.get('end_ns')
    state = {'episode': episode, 'done': False, 'running': False, 'n': stored.get('n', 0), 'count': 0, 'close_count': 0,
             'end_ns': end, 'hits': (), 'chevron_ns': None, 'chevron_last_ns': None, 'close_strafes': 0, 'close_side': None}
    if stored.get('episode') == episode:
        state.update(stored)
    elif end is not None and (ctx.now_ns - end) / 1e6 < _config_values(ctx)['gap_ms']:
        state.update({k: stored[k] for k in ('close_count', 'close_strafes', 'close_side') if k in stored})
    # v5.19/v5.20 (subgoal mode): reset close-approach budget when confirmed objective advances mid-combat
    # P1-2 fix: do NOT overwrite _breakaway_obj_key while running=True or the transition is lost before reset!
    svcs = getattr(ctx, 'services', None)
    if isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None:
        obj_key, obj_txt = _objective(ctx)
        if isinstance(obj_txt, str) and obj_txt.strip() and obj_key:
            prev_obj = ctx.bb.get('_breakaway_obj_key')
            if prev_obj is None:
                ctx.bb.set('_breakaway_obj_key', obj_key)
            elif prev_obj != obj_key and not state.get('running'):
                state['close_count'] = 0
                state['close_strafes'] = 0
                state['close_side'] = None
                ctx.bb.set('_breakaway_obj_key', obj_key)
        # v5.27: Latch clear-enemy objective across 2-line quest HUD swaps within the same combat episode
        # (and across <=2.5s combat signal flickers), clearing only when a confirmed post-clear action verb arrives.
        prev_clear = ctx.bb.get('_clear_enemy_ep')
        if prev_clear is not None and prev_clear != episode:
            prev_end_ns = ctx.bb.get('_combat_end_ns')
            prev_end_ep = ctx.bb.get('_combat_end_ep')
            same_prev_ep = (prev_end_ep == prev_clear)
            if same_prev_ep and _finite(prev_end_ns) and 0.0 <= (episode - float(prev_end_ns)) / 1e6 <= 2500.0:
                ctx.bb.set('_clear_enemy_ep', episode)
            else:
                ctx.bb.set('_clear_enemy_ep', None)
        if _is_clear_enemy_objective(obj_txt):
            ctx.bb.set('_clear_enemy_ep', episode)
        elif _is_post_clear_objective(obj_txt) and ctx.bb.get('_clear_enemy_ep') == episode:
            ctx.bb.set('_clear_enemy_ep', None)
    return state


def _track(ctx, state: dict, cfg: dict) -> None:
    """피격 시각과 이어진 갈매기표를 state에 갱신한다. 같은 틱에 여러 번 불러도 결과가 같다."""
    now, end = ctx.now_ns, state['end_ns']
    hit = ctx.bb.get('hit_ns')
    hits = [t for t in state['hits'] if (now - t) / 1e6 <= cfg['hp_window_ms']]
    if (_finite(hit) and hit >= state['episode'] and (end is None or hit > end) and hit not in hits
            and (now - hit) / 1e6 <= cfg['hp_window_ms']):
        hits.append(hit)
    state['hits'] = tuple(hits)
    start, last = state['chevron_ns'], state['chevron_last_ns']
    aim = ctx.bb.get('aim_good_ns')
    if start is not None and ((now - last) / 1e6 > cfg['chevron_gap_ms'] or any(_finite(t) and t > start for t in (aim, hit))):
        start = last = None
    if _can_fire(ctx) and _frame_fresh(ctx):
        signals = _signals(ctx)
        if signals.get('enemy_seen') is True:
            start = last = None
        elif signals.get('enemy_chevron') is True and (end is None or now > end):
            start = now if start is None else start
            last = now
    state['chevron_ns'], state['chevron_last_ns'] = start, last


_CLEAR_OBJ_RE = re.compile(
    r'\b(?:deal with|defeat|neutralize|eliminate|kill|clear the|take out|take down|subdue|destroy)\b'
)
_CLEAR_NEG_RE = re.compile(
    r"\b(?:don'?t|do not|avoid|without)\s+(?:kill|killing|defeat|neutralize|eliminate|destroy|alert)\b"
)
_POST_CLEAR_OBJ_RE = re.compile(
    r'\b(?:connect|jack in|plug in|talk|speak|meet|leave|exit|escape|follow|ride|drive|get in|'
    r'open|enter|hack|breach|scan|loot|pick up|collect|grab|return|call|wait|sit|use|activate|'
    r'install|upload|download)\b'
)


def _is_clear_enemy_objective(text: Any) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    low = ' '.join(text.lower().split())
    return bool(_CLEAR_OBJ_RE.search(low)) and not bool(_CLEAR_NEG_RE.search(low))


def _is_post_clear_objective(text: Any) -> bool:
    if not isinstance(text, str) or not text.strip() or _is_clear_enemy_objective(text):
        return False
    low = ' '.join(text.lower().split())
    return bool(_POST_CLEAR_OBJ_RE.search(low))


def _why(ctx, state: dict, cfg: dict) -> Optional[str]:
    """지금 새로 돌파할 까닭 'close'|'hp'|'death'|'chevron'. 까닭이 없거나 그 까닭의 상한·간격에 걸리면 None. close는 close_max·
    close_gap_ms, 나머지는 max_per_combat·gap_ms를 따른다(간격은 어느 돌파든 마지막 끝부터)."""
    svcs = getattr(ctx, 'services', None)
    use_sg = isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None
    # v5.20/v5.21/v5.27 (subgoal mode): never run non-shooting breakaway sprints on combat-clear objectives;
    # suppress 'close' breakaway when a clear-enemy line was already latched in this combat episode (2-line HUD swap).
    obj_txt_w = _objective(ctx)[1]
    if use_sg and _is_clear_enemy_objective(obj_txt_w):
        ctx.bb.set('_clear_enemy_ep', state['episode'])
        return None
    clear_latched = use_sg and ctx.bb.get('_clear_enemy_ep') == state['episode']
    end = state['end_ns']
    since_ms = float('inf') if end is None else (ctx.now_ns - end) / 1e6
    sigs = _signals(ctx)
    fire_ns = ctx.bb.get('combat_fire_ns')
    aim_ns = ctx.bb.get('aim_good_ns')
    actively_hitting = (
        sigs.get('reticle_state') == 'red'
        and _finite(fire_ns)
        and 0 <= (ctx.now_ns - float(fire_ns)) / 1e6 <= 1000.0
    )
    if use_sg and actively_hitting:
        return None  # v5.34: never interrupt an active red-reticle burst via close or death/hp fall-through
    bearing = _route_bearing(sigs)
    if (not clear_latched
            and _within_close(_near_dist(ctx, cfg), cfg) and bearing is not None
            and abs(bearing) <= cfg['close_deg']
            and state['close_count'] < cfg['close_max'] and since_ms >= cfg['close_gap_ms']):
        return 'close'
    if state['count'] >= cfg['max_per_combat'] or since_ms < cfg['gap_ms']:
        return None
    # P1-11 fix: Unknown HP (OCR failure) is treated conservatively (False), and thresholds use max_hp ratio
    hp_frac_raw = sigs.get('hp_frac')
    hp_val = sigs.get('hp')
    hp_ratio: Optional[float] = None
    if _finite(hp_frac_raw) and 0.0 <= float(hp_frac_raw) <= 1.2:
        hp_ratio = float(hp_frac_raw)
    elif _finite(hp_val):
        card_hp = svcs.get('card') if isinstance(svcs, Mapping) else None
        hp_fn = getattr(card_hp, 'hp_number', None)
        hp_spec = hp_fn() if callable(hp_fn) else None
        max_hp = float(hp_spec['max_hp']) if (isinstance(hp_spec, Mapping) and _finite(hp_spec.get('max_hp')) and float(hp_spec['max_hp']) > 0) else 200.0
        hp_ratio = float(hp_val) / max_hp
    hp_healthy = hp_ratio is not None and hp_ratio >= 0.425
    recent_fight = any(_finite(ts) and 0 <= (ctx.now_ns - float(ts)) / 1e6 <= 2000.0 for ts in (fire_ns, aim_ns))
    if len(state['hits']) >= cfg['hp_hits']:
        # Never turn back on an enemy while actively landing shots on a live red reticle (v5.9)
        if not actively_hitting and not (use_sg and recent_fight and hp_healthy):
            return 'hp'
    flag = ctx.bb.get('breakaway')
    deaths = flag.get('objective_deaths') if isinstance(flag, dict) else None
    if _is_int(deaths) and deaths >= cfg['min_deaths']:
        # v5.13/v5.15/v5.20/v5.22/v5.36: Don't sprint backwards/wide-flank (>=95 deg) or suicide-rush at t<10s while confirmed healthy;
        # wait up to 1.2s at combat start with 0 hits for auto-hidden full-HP HUD bar to fade in before treating hp=None as critical.
        backwards_turn = bearing is not None and abs(bearing) >= 95.0
        hp_ok_death = hp_ratio is not None and hp_ratio >= 0.475
        elapsed_ep_ms = (ctx.now_ns - state['episode']) / 1e6
        early_combat = 0.0 <= elapsed_ep_ms < 10_000.0
        prev_end_ns = ctx.bb.get('_combat_end_ns')
        combat_flicker = (_finite(prev_end_ns)
                          and 0.0 <= (state['episode'] - float(prev_end_ns)) / 1e6 <= 2500.0)
        hud_fadein = (hp_ratio is None and not state['hits']
                      and not _finite(sigs.get('hit_direction_deg'))
                      and not combat_flicker
                      and 0.0 <= elapsed_ep_ms < 1200.0)
        if not (use_sg and ((recent_fight and hp_healthy) or (backwards_turn and hp_ok_death)
                            or (early_combat and hp_ok_death) or hud_fadein)):
            return 'death'
    start = state['chevron_ns']
    if start is not None and (ctx.now_ns - start) / 1e6 >= cfg['chevron_ms']:
        return 'chevron'
    return None


def _near_dist(ctx, cfg: dict) -> Optional[int]:
    """목표 확정 거리(m). near_m 안이고 확인한 지 dist_fresh_ms 안일 때만."""
    dist = ctx.snap.get('objective_dist')
    if not isinstance(dist, dict):
        return None
    m, t_ns = dist.get('stable_m'), dist.get('stable_t_ns')
    if not _is_int(m) or not _is_int(t_ns) or (ctx.now_ns - t_ns) / 1e6 > cfg['dist_fresh_ms'] or m > cfg['near_m']:
        return None
    return m


def _within_close(dist: Optional[int], cfg: dict) -> bool:
    """목표 확정 거리(_near_dist)가 있고 카드의 close_m 이하이다."""
    return cfg['close_m'] is not None and dist is not None and dist <= cfg['close_m']


def _route_bearing(signals: dict) -> Optional[float]:
    bearing = signals.get('route_bearing')
    return float(bearing) if signals.get('route_visible') and _finite(bearing) else None


def breakaway_ready(ctx) -> bool:
    """돌파가 도는 중이면 전투 중(combat True, 게임 화면)이다. 아니면 지금 새로 시작할 수 있다(모듈 설명). 부를 때마다 기록을 갱신한다."""
    cfg, episode = _config_values(ctx), _episode(ctx)
    if cfg is None or episode is None:
        return False
    state = _state(ctx, episode)
    _track(ctx, state, cfg)
    ctx.bb.set('combat_breakaway', state)
    if state['running']:
        return _can_fire(ctx)
    if not combat_on(ctx) or not _frame_fresh(ctx) or _hp_dead(ctx):
        return False
    if _near_dist(ctx, cfg) is None or _route_bearing(_signals(ctx)) is None:
        return False
    return _why(ctx, state, cfg) is not None


def stuck_outside_breakaway(ctx) -> bool:
    """루트 stuck 가지의 조건(카드에 mission.retreat.breakaway가 있을 때, trees.build_root): bb.stuck이 참이고 돌파가 켜져 있지 않다
    (bb.breakthrough의 active가 True이고 지금이 until_ns 전이면 켜져 있다)."""
    if not ctx.snap.get('stuck'):
        return False
    through = ctx.snap.get('breakthrough')
    return not (isinstance(through, dict) and through.get('active') is True
                and _finite(through.get('until_ns')) and ctx.now_ns < through['until_ns'])


# ---------------------------------------------------------------- 돌파 행동

def _objective(ctx) -> tuple[Optional[str], Optional[str]]:
    """(bb.objective의 id(없으면 글), 글)."""
    obj = ctx.bb.get('objective')
    if not isinstance(obj, dict):
        return None, None
    return obj.get('id') or obj.get('text'), obj.get('text')


class CombatBreakaway:
    """미니맵 경로 쪽으로 돌며 run_ms 동안 forward + sprint, 막히면 점프와 옆걸음을 번갈아. 사격하지 않는다. 지속형이다(모듈 설명)."""

    def __init__(self) -> None:
        self._active = False
        self._result = FAILURE
        self._pressed: list = []

    def start(self, ctx) -> None:
        self._active = False
        self._result = FAILURE
        cfg, episode, forward = _config_values(ctx), _episode(ctx), _key(ctx, 'forward')
        if cfg is None or episode is None or forward is None:
            return
        state = _state(ctx, episode)
        _track(ctx, state, cfg)
        why = _why(ctx, state, cfg)
        state['done'] = True                              # 거절·halt돼도 이 전투에서 한 번 한 것으로 친다
        state['running'] = True
        state['n'] += 1
        state['close_count' if why == 'close' else 'count'] += 1
        ctx.bb.set('combat_breakaway', state)
        card = ctx.services.get('card')
        route_fn = getattr(card, 'minimap_route', None)
        route = route_fn() if callable(route_fn) else None
        deadzone = route.get('turn_deadzone_deg') if isinstance(route, dict) else None
        self._steer = RouteSteer(TURN_DEADZONE_DEG if deadzone is None else float(deadzone))
        self._cfg = cfg
        self._episode = episode
        self._run_keys = [k for k in (forward, _key(ctx, 'sprint')) if k]
        self._side_keys = {side: _key(ctx, side) for side in ('left', 'right')}
        self._jump_key = _key(ctx, 'jump')
        jump_spec = (card.control('jump') if card is not None else None) or {}
        self._jump_ms = int(jump_spec.get('ms', DEFAULT_TAP_MS))
        self._objective_key = _objective(ctx)[0]
        self._t0 = ctx.now_ns
        self._frame: Optional[int] = None                 # 마지막으로 조향한 관측
        self._seen_ns = ctx.now_ns                        # 마지막으로 경로를 본 시각
        self._walking = False
        self._walk_ref: Optional[int] = None              # 걷기 시작·점프·옆걸음 끝(막힘을 다시 보기 시작하는 기준)
        self._strafe: Optional[tuple[str, int]] = None    # (키, 끝 시각)
        self._strafes = 0
        self._jumps = 0
        self._jump_next = True                            # 다음 막힘은 점프(점프 키가 있을 때)
        self._free_ref: Optional[int] = None              # 재무장 뒤 안 막힘(False)이 끊김 없이 이어지기 시작한 시각
        self._last_side: Optional[str] = None
        self._why: Optional[str] = why
        hp0 = _signals(ctx).get('hp')
        self._start_hp: Optional[float] = float(hp0) if _finite(hp0) else None
        h0 = ctx.bb.get('hit_ns')
        self._last_hit_ns: Optional[float] = float(h0) if _finite(h0) else None
        self._hits_during = 0
        self._active = True
        ctx.bb.set('breakthrough', {'active': True, 'until_ns': int(ctx.now_ns) + int((cfg['run_ms'] + 1000) * 1e6)})
        ctx.emit('bt', 'breakaway_start', {'n': state['n'], 'why': why, 'bearing': _route_bearing(_signals(ctx)),
                                           'dist_m': _near_dist(ctx, cfg)})
        release_hold(ctx, 'breakaway')                     # 누르고 있던 발사 키(U10)는 돌파가 시작될 때 놓는다
        stand_before_move(ctx)                             # 웅크렸으면 첫 이동 키보다 먼저 일어선다(U8a)

    def tick(self, ctx) -> Status:
        if not self._active:
            return self._result
        if not _can_fire(ctx):
            return self._finish(ctx, 'combat_off', FAILURE)
        if _hp_dead(ctx):
            return self._finish(ctx, 'dead', FAILURE)
        key, text = _objective(ctx)
        if isinstance(text, str) and text.strip():
            if not self._objective_key:                    # 시작 때 못 읽었으면 처음 읽힌 것이 기준이다
                self._objective_key = key
            elif key != self._objective_key:
                return self._finish(ctx, 'objective', FAILURE)
        left_ms = self._cfg['run_ms'] - (ctx.now_ns - self._t0) / 1e6
        if left_ms <= 0:
            return self._finish(ctx, 'done', SUCCESS)
        # v5.9: Track fresh hits taken during breakaway; abort early if wedged while taking fire
        # so hit_turn / dodge / engage can fight back instead of staring into a wall getting shot!
        cur_hit = ctx.bb.get('hit_ns')
        if _finite(cur_hit) and (self._last_hit_ns is None or float(cur_hit) > self._last_hit_ns):
            self._last_hit_ns = float(cur_hit)
            if float(cur_hit) > self._t0:
                self._hits_during += 1
        elapsed_ms = (ctx.now_ns - self._t0) / 1e6
        if self._why != 'close' and elapsed_ms >= 1500.0 and self._hits_during >= 1:
            sv = ctx.snap.get('stuck_v5')
            if isinstance(sv, Mapping):
                st_t = sv.get('t_ns')
                ps = sv.get('p_stuck')
                pf = sv.get('p_false_freeze', 0.0)
                st_ms = sv.get('streak_ms', 0.0)
                if (_finite(st_t) and _finite(ps) and _finite(pf) and _finite(st_ms)
                        and 0.0 <= (ctx.now_ns - float(st_t)) / 1e6 <= 1000.0
                        and float(ps) >= 0.70 and float(st_ms) >= 1500.0 and float(pf) < 0.50):
                    return self._finish(ctx, 'stalled', FAILURE)
            cur_hp = _signals(ctx).get('hp')
            hp_lost = (self._start_hp - float(cur_hp)) if (self._start_hp is not None and _finite(cur_hp)) else 0.0
            if (self._strafes + self._jumps) >= 2 and (self._hits_during >= 2 or hp_lost >= 25.0):
                return self._finish(ctx, 'stalled', FAILURE)
        reason = self._follow(ctx) or self._move(ctx, left_ms)
        if reason is not None:
            return self._finish(ctx, reason, FAILURE)
        return RUNNING

    def halt(self, ctx) -> None:
        if self._active:
            self._finish(ctx, 'halted', FAILURE)

    @staticmethod
    def _steer_around_obstacle(ctx, bearing: float) -> float:
        """v5.16 (subgoal mode): bend breakaway bearing into an open aisle/doorway within +-55 deg
        whenever the forward center is blocked by a shelf, counter, or door jamb."""
        svcs = getattr(ctx, 'services', None)
        if not (isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None):
            return bearing
        if abs(bearing) > 55.0:
            return bearing
        now = ctx.now_ns
        dc = depth_cues(ctx.snap, now)
        aff = ctx.snap.get('affordance')
        probs = getattr(aff, 'probs', None) if aff is not None else None
        aff_t = getattr(aff, 't_ns', None) if aff is not None else None
        use_aff = (probs is not None and getattr(probs, 'shape', None) == (16, 4)
                   and _finite(aff_t) and 0.0 <= (now - float(aff_t)) / 1e6 <= 1000.0)
        center_blocked = dc.get('front_blocked') is True
        if use_aff and not center_blocked:
            cw = [float(probs[c, 0]) for c in range(6, 10)]
            ct = [float(probs[c, 2]) for c in range(6, 10)]
            if (all(_finite(v) for v in cw) and sum(cw) / 4.0 < 0.45) or (all(_finite(v) for v in ct) and sum(ct) / 4.0 >= 0.55):
                center_blocked = True
        if not center_blocked:
            return bearing
        raw_fov = getattr(aff, 'hfov_deg', 80.0) if use_aff else 80.0
        hfov = float(raw_fov) if (_finite(raw_fov) and 20.0 <= float(raw_fov) <= 140.0) else 80.0
        best_score = -1e9
        best_yaw: Optional[float] = None
        if use_aff:
            for c in range(16):
                wv, tv, hv = float(probs[c, 0]), float(probs[c, 2]), float(probs[c, 3])
                if not (_finite(wv) and _finite(tv) and _finite(hv)):
                    continue
                if wv < 0.55 or tv >= 0.45 or hv >= 0.65:
                    continue
                cyaw = ((c + 0.5) / 16.0 - 0.5) * hfov
                delta = abs(((cyaw - bearing + 180.0) % 360.0) - 180.0)
                if delta > 55.0:
                    continue
                sc = wv - 0.40 * tv - 0.30 * hv - 0.004 * delta
                if sc > best_score:
                    best_score, best_yaw = sc, cyaw
        else:
            view = ctx.snap.get('view')
            strips = view.get('strips') if (isinstance(view, Mapping) and _finite(view.get('t_ns'))
                                            and 0.0 <= (now - float(view['t_ns'])) / 1e6 <= 1000.0) else None
            if isinstance(strips, (list, tuple)) and len(strips) == 16:
                for c in range(16):
                    if not _finite(strips[c]) or float(strips[c]) < 0.55:
                        continue
                    cyaw = ((c + 0.5) / 16.0 - 0.5) * hfov
                    delta = abs(((cyaw - bearing + 180.0) % 360.0) - 180.0)
                    if delta > 55.0:
                        continue
                    sc = float(strips[c]) - 0.004 * delta
                    if sc > best_score:
                        best_score, best_yaw = sc, cyaw
        return best_yaw if best_yaw is not None else bearing

    def _follow(self, ctx) -> Optional[str]:
        """새 관측이면 경로 쪽으로 돌고 걷기를 정한다. 끝낼 까닭('route_lost'|'refused')이 있으면 돌려준다."""
        obs = ctx.snap.get('obs')
        if obs.frame_id == self._frame:
            return None
        self._frame = obs.frame_id
        signals = _signals(ctx)
        bearing = _route_bearing(signals)
        if bearing is None:                                # 돌지 않고 마지막 걷기를 이어간다
            return 'route_lost' if (ctx.now_ns - self._seen_ns) / 1e6 > self._cfg['lost_ms'] else None
        self._seen_ns = ctx.now_ns
        # P1-3 fix: advance RouteSteer on raw bearing+branches first so multi-branch tracking stays clean
        # and 35..55 deg obstacle bends are NOT rejected by JUMP_DEG=35.0 or overwritten by _match_set().
        steer = self._steer.step(bearing, obs.t_ns, _branches(signals.get('route_branches')))
        if steer is None:                                  # 튀는 판독
            return None
        aim_bearing = self._steer_around_obstacle(ctx, bearing)
        if abs(aim_bearing - bearing) > 1e-3:
            dz = float(getattr(self._steer, 'deadzone_deg', TURN_DEADZONE_DEG))
            turn_deg = max(-35.0, min(35.0, aim_bearing * 0.7)) if abs(aim_bearing) > dz else 0.0
            fwd = abs(aim_bearing) < 60.0
        else:
            turn_deg = steer.turn_deg
            fwd = steer.forward
        if turn_deg and not _send_look(ctx, look_units(ctx.services.get('card'), turn_deg)):
            return 'refused'
        self._walking = fwd
        return None

    def _move(self, ctx, left_ms: float) -> Optional[str]:
        """옆걸음이나 달리기 키를 누르거나 뗀다(막히면 점프 탭도). 끝낼 까닭('stalled'|'refused')이 있으면 돌려준다."""
        now = ctx.now_ns
        if self._strafe is not None:
            key, until = self._strafe
            if now < until:
                return self._hold(ctx, [key], min((until - now) / 1e6, left_ms))
            self._release(ctx)
            self._strafe = None
            self._walk_ref = now
        if not self._walking:
            self._release(ctx)
            self._walk_ref = None
            return None
        if self._walk_ref is None:
            self._walk_ref = now
        if not self._stalled(ctx):
            return self._hold(ctx, self._run_keys, left_ms)
        if self._jumps + self._strafes >= self._cfg['stall_max']:
            return 'stalled'
        if self._jump_key is not None and self._jump_next:
            return self._jump(ctx, left_ms)
        self._jump_next = True                             # 옆걸음 차례를 썼다(옆걸음 키가 없어도)
        side, ms = self._next_strafe(ctx)
        if side is None:
            return self._hold(ctx, self._run_keys, left_ms)
        self._release(ctx)
        self._strafe = (side, now + int(ms * 1e6))
        self._strafes += 1
        return self._hold(ctx, [side], min(ms, left_ms))

    def _stalled(self, ctx) -> bool:
        """막힘 판정이 성립한다. 재무장 시간 뒤 안 막힘(False)이 stall_ms 이상 끊김 없이 이어지면 다음 막힘은 다시 점프부터다."""
        if (ctx.now_ns - self._walk_ref) / 1e6 < self._cfg['stall_rearm_ms']:
            self._free_ref = None                          # 새 점프·옆걸음·걷기: 안 막힘을 다시 센다
            return False
        cues = motion_cues(ctx.snap, ctx.now_ns, _body_yaw_deg(ctx))
        if cues['motion_stalled'] is not False:
            self._free_ref = None
        elif self._free_ref is None:
            self._free_ref = ctx.now_ns
        elif (ctx.now_ns - self._free_ref) / 1e6 >= self._cfg['stall_ms']:
            self._jump_next = True
        return cues['motion_stalled'] is True and cues['stalled_ms'] is not None and cues['stalled_ms'] >= self._cfg['stall_ms']

    def _jump(self, ctx, left_ms: float) -> Optional[str]:
        """달리기 키를 누른 채 점프하고 막힘을 지금부터 다시 본다. 입력이 거절되면 'refused'."""
        self._jump_next = False
        self._jumps += 1
        self._walk_ref = ctx.now_ns
        reason = self._hold(ctx, self._run_keys, left_ms)
        if reason is None and not ctx.actuator.send(Intent('tap', key=self._jump_key, ms=self._jump_ms, tag=TAG)):
            reason = 'refused'
        return reason

    def _next_strafe(self, ctx) -> tuple[Optional[str], float]:
        """이번 옆걸음의 (키, 길이 ms). 그 쪽 키가 없으면 키는 None. 근거리(목표 확정 거리 <= close_m)면 이 전투의 근거리 옆걸음 순번으로
        길이를 고르고 직전 근거리 옆걸음의 반대쪽이며, 그 순번과 쪽을 bb.combat_breakaway에 남긴다(모듈 설명). 도는 동안 전투가 바뀌어
        그 기록이 다른 전투의 것이면 남기지 않는다."""
        near = _within_close(_near_dist(ctx, self._cfg), self._cfg)
        state = _state(ctx, self._episode)
        ms, side = self._cfg['strafe_ms'], None
        if near:
            steps = self._cfg['close_strafes_ms']
            ms = steps[min(state['close_strafes'], len(steps) - 1)]
            if state['close_side'] is not None:
                side = 'right' if state['close_side'] == 'left' else 'left'
        if side is None:
            depth = depth_cues(ctx.snap, ctx.now_ns)
            side = _open_side(depth['side_open_left'], depth['side_open_right'])
        if side is None:                                   # 신호 없음·차이 작음: 번갈아, 왼쪽부터(근거리 첫 옆걸음은 왼쪽)
            side = 'right' if not near and self._last_side == 'left' else 'left'
        key = self._side_keys[side]
        if key is not None:
            self._last_side = side
            stored = ctx.bb.get('combat_breakaway')
            if near and not (isinstance(stored, dict) and stored.get('episode') != self._episode):
                state.update(close_strafes=state['close_strafes'] + 1, close_side=side)
                ctx.bb.set('combat_breakaway', state)
        return key, ms

    def _hold(self, ctx, keys: list, left_ms: float) -> Optional[str]:
        """keys를 누른다. 입력이 거절되면 'refused'."""
        lease = max(1, min(LEASE_MS, int(left_ms)))
        for key in keys:
            if key not in self._pressed:
                self._pressed.append(key)
            if not ctx.actuator.send(Intent('hold', key=key, ms=lease, tag=TAG)):
                return 'refused'
        return None

    def _release(self, ctx) -> None:
        for key in self._pressed:
            ctx.actuator.send(Intent('release', key=key, tag=TAG))
        self._pressed = []

    def _finish(self, ctx, reason: str, status: Status) -> Status:
        self._active = False
        self._result = status
        self._release(ctx)
        state = _state(ctx, self._episode)
        state.update(running=False, end_ns=ctx.now_ns, hits=(), chevron_ns=None, chevron_last_ns=None)
        ctx.bb.set('combat_breakaway', state)
        ctx.bb.set('breakthrough', {'active': False, 'until_ns': int(ctx.now_ns)})
        ctx.emit('bt', 'breakaway_end', {'reason': reason, 'ms': int((ctx.now_ns - self._t0) / 1e6),
                                         'strafes': self._strafes, 'jumps': self._jumps})
        return status


def breakaway_ms(spec: dict) -> float:
    """돌파 한 번을 감싸는 Timeout: run_ms + 끝 틱 여유 1초."""
    return _values(spec.get('breakaway'))['run_ms'] + 1000


def register_breakaway_leaves(registry: Any) -> None:
    registry.register_condition('breakaway_ready', breakaway_ready)
    registry.register_condition('stuck_outside_breakaway', stuck_outside_breakaway)
    registry.register_action('combat_breakaway', CombatBreakaway)
