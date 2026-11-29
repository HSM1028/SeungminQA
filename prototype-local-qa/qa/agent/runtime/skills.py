"""글자를 읽고 그것에 맞춰 움직이는 스킬 잎과 과제 표시 잎.

블랙보드의 `text`(느린 지각이 씀)와 `target`(SLM 답을 Main이 적용)을 읽기만 한다.
틱 안에서 OCR·하위 프로세스·파일·sleep을 쓰지 않는다.
  bb['text']   {영역: {'text', 'raw', 't_ns'}}
  bb['target'] {'target': str, 'where': 'left'|'center'|'right'|'none', 't_ns': int}
  bb['target_doubt'] {'objective': 현재 목표 id|None, 'fails': int, 'until_ns': int}  (doubt_target이 씀)
서비스(ctx.services): card(조작 이름 → 키), slm(ask(kind, ctx, **kw) -> bool).
"""
from __future__ import annotations

from typing import Any, Optional

from agent.bt.registry import HOLD_LEASE_MS, Registry
from agent.contracts import Intent, Status
from agent.perception.ocr import fuzzy, matches
from agent.runtime.leaves import look_units

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

TEXT_FRESH_MS = 1500
"""글자를 읽은 지 이 안이면 신선하다(지속형 행동과 objective_text_is의 기본)."""

PROMPT_FRESH_MS = 700
"""prompt_now의 기본 신선도. 안내는 2 Hz로 읽으므로 한두 번 읽은 안이다."""

TARGET_FRESH_MS = 2500
TASK_ROI = 'task'
LOOK_UNITS = 120
_WHERE = ('left', 'center', 'right', 'none')


# ---------------------------------------------------------------- 읽기 도우미

def _fresh(ctx, t_ns: Any, max_age_ms: float) -> bool:
    return isinstance(t_ns, (int, float)) and (ctx.now_ns - t_ns) / 1e6 <= max_age_ms


def _entry(ctx, roi: str, max_age_ms: float) -> Optional[dict]:
    """그 영역의 신선한 글자 기록. 없거나 낡았으면 None."""
    table = ctx.snap.get('text')
    e = table.get(roi) if isinstance(table, dict) else None
    if isinstance(e, dict) and _fresh(ctx, e.get('t_ns'), max_age_ms):
        return e
    return None


def _has(ctx, roi: str, pattern: str, max_age_ms: float) -> bool:
    e = _entry(ctx, roi, max_age_ms)
    if e is None:
        return False
    text = str(e.get('text', ''))
    return matches(text, pattern) or fuzzy(text, pattern)


def _target(ctx, max_age_ms: float) -> Optional[dict]:
    t = ctx.snap.get('target')
    if isinstance(t, dict) and t.get('where') in _WHERE and _fresh(ctx, t.get('t_ns'), max_age_ms):
        return t
    return None


def _objective_id(ctx) -> Optional[str]:
    cur = ctx.bb.get('objective')
    return cur.get('id') if isinstance(cur, dict) else None


def _doubted(ctx) -> bool:
    """지금 목표에서 SLM의 답을 믿지 않는 기간이다(doubt_target이 적은 until_ns 전).
    이 키와 목표는 틱을 도는 쪽만 쓰므로 틱 시작 때 찍은 ctx.snap이 아니라 ctx.bb를 읽는다.
    그래야 같은 틱에 방금 적은 불신이나 방금 바뀐 목표가 바로 보인다."""
    d = ctx.bb.get('target_doubt')
    return (isinstance(d, dict) and d.get('objective') == _objective_id(ctx)
            and isinstance(d.get('until_ns'), (int, float)) and ctx.now_ns < d['until_ns'])


def _key(ctx, name: str) -> Optional[str]:
    card = ctx.services.get('card')
    control = card.control(name) if card is not None else None
    return control.get('key') if control else None


# ---------------------------------------------------------------- 조건

def text_seen(ctx, roi: str, pattern: str, max_age_ms: float = TEXT_FRESH_MS) -> bool:
    """그 영역의 글자가 pattern과 맞고 읽은 지 max_age_ms 안."""
    return _has(ctx, roi, pattern, max_age_ms)


def prompt_now(ctx, roi: str, pattern: str, max_age_ms: float = PROMPT_FRESH_MS) -> bool:
    """text_seen이면서, 그 글자를 읽은 프레임이 마지막 시점 회전보다 뒤다.
    돌기 전에 읽은 안내는 지금 화면의 것이 아니다(돌아선 뒤의 E는 쓸모없다).
    마지막 회전 시각(actuator.last_look_ns)을 알 수 없으면 신선도만 본다."""
    if not _has(ctx, roi, pattern, max_age_ms):
        return False
    looked = getattr(ctx.actuator, 'last_look_ns', None)
    if not isinstance(looked, (int, float)):
        return True
    return _entry(ctx, roi, max_age_ms)['t_ns'] > looked


def text_any(ctx, roi: str, max_age_ms: float = TEXT_FRESH_MS) -> bool:
    """그 영역에 (신선한) 글자가 있다."""
    e = _entry(ctx, roi, max_age_ms)
    return e is not None and bool(str(e.get('text', '')).strip())


def target_seen(ctx, where: Optional[str] = None, max_age_ms: float = TARGET_FRESH_MS) -> bool:
    """신선한 target이 있고, where가 주어지면 같은 쪽, 없으면 none이 아닌 것.
    where가 없을 때는 불신 중(doubt_target)이면 그 답을 믿지 않아 False."""
    t = _target(ctx, max_age_ms)
    if t is None:
        return False
    if where is not None:
        return t['where'] == where
    return t['where'] != 'none' and not _doubted(ctx)


def objective_text_is(ctx, pattern: str) -> bool:
    """과제 문구 영역(task)이 pattern과 맞다."""
    return _has(ctx, TASK_ROI, pattern, TEXT_FRESH_MS)


# ---------------------------------------------------------------- 즉시형 행동

def locate(ctx, target: str) -> Status:
    """target이 어느 쪽에 보이는지 SLM에 묻는다. 기다리지 않는다. 요청을 넣었으면 SUCCESS.
    불신 중(doubt_target)에는 묻지 않고 FAILURE(그동안은 GPU를 쓰지 않는다)."""
    bridge = ctx.services.get('slm')
    if bridge is None or not str(target).strip() or _doubted(ctx):
        return FAILURE
    return SUCCESS if bridge.ask('locate_target', ctx, target=target) else FAILURE


def turn_to_target(ctx, units: int = LOOK_UNITS) -> Status:
    """target이 왼쪽이면 -units, 오른쪽이면 +units만큼 시점을 돌린다. 가운데는 그대로 SUCCESS.
    돌았으면 그 답을 지운다(화면이 바뀌었다)."""
    t = _target(ctx, TARGET_FRESH_MS)
    if t is None or t['where'] == 'none':
        return FAILURE
    if t['where'] == 'center':
        return SUCCESS
    dx = -int(units) if t['where'] == 'left' else int(units)
    if not ctx.actuator.send(Intent('move', dx=dx, dy=0, tag='look')):
        return FAILURE
    ctx.bb.set('target', None)      # 돌기 전의 답이다. 같은 답으로 또 돌지 않게 새 답을 기다린다
    return SUCCESS


def doubt_target(ctx, base_ms: float = 5000, max_ms: float = 60000) -> Status:
    """답을 따라 접근했는데 기대한 결과가 안 났다. 그 답을 한동안 믿지 않는다(지수 백오프).
    같은 목표에서 연달아 헛걸음할수록 base_ms, 2배, 4배...로 늘고 max_ms에서 멈춘다.
    목표가 바뀌면 처음부터 센다. 지금 답은 지운다."""
    objective = _objective_id(ctx)
    prev = ctx.bb.get('target_doubt')
    fails = prev.get('fails', 0) if isinstance(prev, dict) and prev.get('objective') == objective else 0
    fails += 1
    block_ms = min(max_ms, base_ms * 2 ** (fails - 1))
    ctx.bb.set('target_doubt', {'objective': objective, 'fails': fails,
                                'until_ns': ctx.now_ns + int(block_ms * 1_000_000)})
    ctx.bb.set('target', None)
    ctx.emit('bt', 'target_doubt', {'objective': objective, 'fails': fails, 'block_ms': block_ms})
    return SUCCESS


def mark_objective(ctx, id: str, type: str, text: str = '') -> Status:
    """과제를 시작했다고 알린다. 같은 id가 이미 현재 목표면 다시 내지 않는다."""
    cur = ctx.bb.get('objective')
    if isinstance(cur, dict) and cur.get('id') == id:
        return SUCCESS
    ctx.emit('bt', 'objective_start', {'id': id, 'type': type, 'text': text})
    ctx.bb.set('objective', {'id': id, 'type': type, 'text': text, 't_ns': ctx.now_ns})
    return SUCCESS


def complete_objective(ctx, ok: bool = True, id: Optional[str] = None) -> Status:
    """현재 목표가 있으면 끝났다고 알리고 비운다. 없으면 아무것도 하지 않고 SUCCESS.
    id를 주면 현재 목표가 그 id일 때만 닫는다(과제가 끊겼다 다시 돌 때 지난 단계를 정리하는 용도)."""
    cur = ctx.bb.get('objective')
    if isinstance(cur, dict) and (id is None or cur.get('id') == id):
        ctx.emit('bt', 'objective_done',
                 {'id': cur.get('id'), 'ok': bool(ok), 'ms': (ctx.now_ns - cur.get('t_ns', ctx.now_ns)) / 1e6})
        ctx.bb.set('objective', None)
    return SUCCESS


def set_pitch(ctx, degrees: float = 0) -> Status:
    """시점을 수평에서 degrees만큼 아래로(음수면 위로) 맞춘다. 지금까지 이 잎이 보낸 양을 블랙보드
    (pitch_units)에 적어 두고 모자란 만큼만 움직이므로, 여러 번 불러도 쌓이지 않는다.
    낮은 물체(허리 높이의 단말기 등)는 조준점이 물체 위로 지나가 상호작용 안내가 뜨지 않는다."""
    want = look_units(ctx.services.get('card'), degrees)
    have = ctx.bb.get('pitch_units') or 0
    if want == have:
        return SUCCESS
    if not ctx.actuator.send(Intent('move', dx=0, dy=want - have, tag='look')):
        return FAILURE
    ctx.bb.set('pitch_units', want)
    return SUCCESS


def finish_goal(ctx, ok: bool = True) -> Status:
    """세션 목표를 끝냈다고 적고 비운다. 루트는 목표가 없으면 과제 가지를 건너뛰고 기본 행동을 한다."""
    goal = ctx.bb.get('goal')
    if isinstance(goal, dict):
        ctx.bb.set('goal_done', {'type': goal.get('type'), 'ok': bool(ok), 't_ns': ctx.now_ns})
        ctx.bb.set('goal', None)
    return SUCCESS


# ---------------------------------------------------------------- 지속형 행동

class _UntilText:
    """글자 조건이 될 때까지 (키를 누르며) 기다린다. 끝나거나 선점되면 누르던 키를 뗀다.

    gone이 거짓이면 글자가 보일 때, 참이면 신선한 읽기에서 글자가 안 보일 때 SUCCESS.
    읽기가 낡았으면(OCR이 멎음) 사라졌다고 보지 않는다. ms가 지나면 FAILURE.
    """

    def __init__(self, control: Optional[str], roi: str, pattern: str, ms: float, gone: bool) -> None:
        self.control = control
        self.roi = roi
        self.pattern = pattern
        self.ms = ms
        self.gone = gone
        self._key: Optional[str] = None
        self._t0 = 0
        self._pressed = False

    def start(self, ctx) -> None:
        self._key = _key(ctx, self.control) if self.control else None
        self._t0 = ctx.now_ns
        self._pressed = False

    def _done(self, ctx) -> bool:
        if not self.gone:
            return _has(ctx, self.roi, self.pattern, TEXT_FRESH_MS)
        return _entry(ctx, self.roi, TEXT_FRESH_MS) is not None and not _has(
            ctx, self.roi, self.pattern, TEXT_FRESH_MS)

    def tick(self, ctx) -> Status:
        if self.control and self._key is None:
            return FAILURE
        if self._done(ctx):
            self._release(ctx)
            return SUCCESS
        elapsed_ms = (ctx.now_ns - self._t0) / 1e6
        if elapsed_ms >= self.ms:
            self._release(ctx)
            return FAILURE
        if self._key is not None:
            lease = max(1, min(HOLD_LEASE_MS, int(self.ms - elapsed_ms)))
            self._pressed = True
            if not ctx.actuator.send(Intent('hold', key=self._key, ms=lease, tag=self.control)):
                self._release(ctx)
                return FAILURE
        return RUNNING

    def halt(self, ctx) -> None:
        self._release(ctx)

    def _release(self, ctx) -> None:
        if self._pressed and self._key is not None:
            ctx.actuator.send(Intent('release', key=self._key, tag=self.control))
        self._pressed = False


class WalkUntilText(_UntilText):
    """조작(기본 forward)을 누른 채 걷다가 글자가 보이면 떼고 SUCCESS, ms가 지나면 FAILURE."""

    def __init__(self, roi: str, pattern: str, control: str = 'forward', ms: float = 4000) -> None:
        super().__init__(control, roi, pattern, ms, False)


class HoldUntilText(_UntilText):
    """조작을 누르고 있다가 글자가 보이면(gone이면 사라지면) 떼고 SUCCESS, ms가 지나면 FAILURE."""

    def __init__(self, control: str, roi: str, pattern: str, ms: float = 3000, gone: bool = False) -> None:
        super().__init__(control, roi, pattern, ms, bool(gone))


class WaitForText(_UntilText):
    """아무것도 누르지 않고 글자가 보일 때(gone이면 사라질 때)까지 기다린다."""

    def __init__(self, roi: str, pattern: str, ms: float = 5000, gone: bool = False) -> None:
        super().__init__(None, roi, pattern, ms, bool(gone))


def register_skill_leaves(registry: Registry) -> None:
    registry.register_condition('text_seen', text_seen)
    registry.register_condition('prompt_now', prompt_now)
    registry.register_condition('text_any', text_any)
    registry.register_condition('target_seen', target_seen)
    registry.register_condition('objective_text_is', objective_text_is)
    registry.register_action('locate', locate, instant=True)
    registry.register_action('turn_to_target', turn_to_target, instant=True)
    registry.register_action('doubt_target', doubt_target, instant=True)
    registry.register_action('mark_objective', mark_objective, instant=True)
    registry.register_action('complete_objective', complete_objective, instant=True)
    registry.register_action('finish_goal', finish_goal, instant=True)
    registry.register_action('set_pitch', set_pitch, instant=True)
    registry.register_action('walk_until_text', WalkUntilText)
    registry.register_action('hold_until_text', HoldUntilText)
    registry.register_action('wait_for_text', WaitForText)
