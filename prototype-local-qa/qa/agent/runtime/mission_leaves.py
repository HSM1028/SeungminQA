"""게임 중 상호작용 안내(prompt)와 대화 선택지(choice)를 누르는 BT 잎. 설정은 카드의 mission 절에서만 읽는다.

  조건  prompt_usable, prompt_cue_near, dialog_text_denied, choice_repeated
  행동  press_prompt(지속형), press_prompt_cue(지속형), press_choice(즉시형)

카드에 mission이나 해당 하위 절(prompt/choice)이 없으면 조건은 거짓, 행동은 FAILURE다.
블랙보드(틱을 도는 쪽만 쓴다):
  bb['mission_prompt'] {'text': 마지막으로 누른 정규화 글자, 'tries': int, 'blocked': {정규화 글자: until_ns}}
  bb['mission_choice'] {'text': 마지막으로 고른 정규화 prompt 글자('' 가능), 'count': int}
  bb['talk_pressed_ns'] int  안내·선택 키를 보낸 마지막 시각(mission_talk.TalkHold가 읽는다)
글자는 느린 지각이 쓴 `text`(snap)를 읽기만 한다. 틱 안에서 OCR·파일·sleep을 쓰지 않는다.
안내 키 상자(빠른 지각 신호 obs.signals.prompt_cue): 안내는 그 대상을 마주 볼 때만 0.3~0.6초 떠서 2 Hz OCR이 놓치거나 깨진 글자로
읽는다(25차 20261205-082910: 안내 두 번, 살아 있는 prompt 읽기 281번 가운데 허용 단어 0번). 그래서 prompt.cue_m이 있으면 신호가 참이고
확정 목표 거리(objective_dist.stable_m, 낡아도 쓴다: 바로 옆이면 마커가 가려 거리를 못 읽는다)가 cue_m 이하일 때 글자 없이 누른다
(prompt_cue_near -> press_prompt_cue). 목표 가까이에서 뜬 안내는 그 목표의 대화일 가능성이 크고, 줍기 같은 다른 안내를 눌러도
금지 화면으로 가지 않는다(빨간 안내 'Break in'·'(Disabled)'는 지각이 deny_ranges로 걸러 prompt_cue가 거짓이다). 차단 키는 '(cue)'다.
차단은 두 곳에서 온다: bb.mission_prompt.blocked(누른 뒤에도 안내가 남음, 이 잎들이 쓴다)와 bb.talk_hold.block(누름 뒤 대화가 확인되지
않음, mission_talk.TalkHold가 쓴다: 29차 서 있는 NPC의 '[F] Talk' bark).
prompt.cue_x {origin, step}이 있으면 차단 키에 F 상자 x 구간을 넣는다('(cue@50)': 구간 가운데 x의 100배). 안내 줄이 가운데 정렬이라
x가 글자 길이를 나타낸다. 30차 20261205-101106: 서 있는 NPC '[F] Talk'(x 0.497)의 실패가 '(cue)'를 막아 181.9~183초 보닛 NPC의
'[F] Continue conversation'(x 0.431)을 누르지 못했다. 사이버펑크 카드는 origin 0.431, step 0.066이라 두 값이 구간 가운데에 오고
경계(0.464)까지 0.033(1280 폭에서 42 px) 남는다. 없으면 키는 '(cue)' 하나다.
Enter 키(enter·return이 이름에 든 키)는 어떤 경우에도 누르지 않는다.
입력 안전 문(12-06 Head U12, mission_gate): 카드에 mission.safety_gate가 있으면 두 안내 조건과 두 누름 잎(첫 누름과 다시 누름 모두)은
prompt_block이 이유를 내는 동안(전투·전투 직후·적 표시·차량) 누르지 않는다(누름 잎은 FAILURE).
글자 없는 안내(press_prompt_cue와 그 조건)는 적대 구역(area_hostile True, cue_block, U12b)에서도 누르지 않는다.
"""
from __future__ import annotations

import math
import re
from typing import Any, Optional

from agent.bt.registry import Registry
from agent.contracts import Intent, Status, resolve
from agent.runtime.leaves import DEFAULT_TAP_MS
from agent.runtime.mission_gate import cue_block, prompt_block
from agent.runtime.skills import _entry, _key

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

MIN_CHARS = 3
FRESH_MS = 1500
RETRY_MS = 1500
TRIES = 2
BLOCK_MS = 60000
REPEAT_MAX = 4

_NON_ALNUM = re.compile(r'[^0-9a-z ]+')


# ---------------------------------------------------------------- 도우미

def _norm(text: Any) -> str:
    """소문자, 영숫자와 공백만 남기고 공백 하나로."""
    return ' '.join(_NON_ALNUM.sub('', str(text).lower()).split())


def _chars(norm: str) -> int:
    return len(norm.replace(' ', ''))


def _num(section: dict, name: str, default: float) -> float:
    v = section.get(name, default)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else default


def _section(ctx, name: str) -> Optional[dict]:
    """카드의 mission[name] 절. 카드나 절이 없으면 None."""
    card = ctx.services.get('card')
    getter = getattr(card, 'mission', None)
    mission = getter() if callable(getter) else None
    section = mission.get(name) if isinstance(mission, dict) else None
    return section if isinstance(section, dict) else None


def _prompt_entry(ctx, cfg: dict) -> Optional[dict]:
    roi = cfg.get('roi')
    if not isinstance(roi, str):
        return None
    return _entry(ctx, roi, _num(cfg, 'fresh_ms', FRESH_MS))


def _listed(norm: str, items: Any) -> bool:
    """items 가운데 하나(정규화)가 글자 안에 들어 있는가. 빈 항목은 건너뛴다."""
    if not isinstance(items, (list, tuple)):
        return False
    for item in items:
        p = _norm(item)
        if p and p in norm:
            return True
    return False


def _denied(norm: str, cfg: dict) -> bool:
    return _listed(norm, cfg.get('deny'))


def _allowed(norm: str, cfg: dict) -> bool:
    allow = cfg.get('allow')
    return not allow or _listed(norm, allow)


def _is_enter(key: str) -> bool:
    k = str(key).lower()
    return 'enter' in k or 'return' in k


def _control_key(ctx, name: Any) -> Optional[str]:
    """조작 이름의 키. 없거나 Enter면 None."""
    if not isinstance(name, str):
        return None
    key = _key(ctx, name)
    return key if key and not _is_enter(key) else None


def _tap_ms(ctx, name: str) -> int:
    spec = ctx.services['card'].control(name) or {}
    ms = spec.get('ms', DEFAULT_TAP_MS)
    return int(ms) if isinstance(ms, (int, float)) and not isinstance(ms, bool) else DEFAULT_TAP_MS


def _tap(ctx, name: str, key: str, *, start_talk_hold: bool = True) -> bool:
    """안내·선택 키를 탭한다. 대화 선택지/레거시 안내일 때만 bb.talk_pressed_ns를 써 TalkHold(10s 대기)를 켠다."""
    ok = bool(ctx.actuator.send(Intent('tap', key=key, ms=_tap_ms(ctx, name), tag=name)))
    if ok and start_talk_hold:
        ctx.bb.set('talk_pressed_ns', ctx.now_ns)
    return ok


def _blocked_until(ctx, norm: str) -> Optional[float]:
    state = ctx.bb.get('mission_prompt')
    blocked = state.get('blocked') if isinstance(state, dict) else None
    until = blocked.get(norm) if isinstance(blocked, dict) else None
    return until if isinstance(until, (int, float)) else None


def _talk_blocked(ctx, norm: str) -> bool:
    """TalkHold가 대화 없이 끝난 누름의 안내를 막았다(bb.talk_hold.block)."""
    hold = ctx.bb.get('talk_hold')
    block = hold.get('block') if isinstance(hold, dict) else None
    if not isinstance(block, dict) or block.get('text') != norm:
        return False
    until = block.get('until_ns')
    return isinstance(until, (int, float)) and ctx.now_ns < until


def _is_blocked(ctx, norm: str) -> bool:
    until = _blocked_until(ctx, norm)
    return (until is not None and ctx.now_ns < until) or _talk_blocked(ctx, norm)


def _locked_memory(ctx):
    mem = ctx.bb.get('_locked_prompt_mem') if getattr(ctx, 'bb', None) is not None else None
    if mem is None:
        from agent.perception.prompt_classifier import LockedPromptMemory
        mem = LockedPromptMemory()
        if getattr(ctx, 'bb', None) is not None:
            ctx.bb.set('_locked_prompt_mem', mem)
    return mem


def _usable_text(ctx, cfg: dict, entry: Optional[dict]) -> Optional[str]:
    """누를 만한 안내면 그 정규화 글자, 아니면 None(길이·deny·allow·차단·opt-in 의미 분류를 본다)."""
    if entry is None:
        return None
    raw_text = str(entry.get('text', ''))
    norm = _norm(raw_text)
    if _chars(norm) < _num(cfg, 'min_chars', MIN_CHARS) or _denied(norm, cfg) or _is_blocked(ctx, norm):
        return None
    if cfg.get('semantic') is True:
        from agent.perception.prompt_classifier import classify_prompt
        obj = ctx.snap.get('objective') if isinstance(ctx.snap, dict) else None
        qtext = str(obj.get('text') or '') if isinstance(obj, dict) else ''
        if not qtext and isinstance(ctx.snap.get('text'), dict):
            qentry = ctx.snap['text'].get('quest')
            qtext = str(qentry.get('text') if isinstance(qentry, dict) else (qentry or ''))
        verdict = classify_prompt(
            raw_text,
            quest_text=qtext,
            extra_allow=cfg.get('allow') or (),
            extra_deny=cfg.get('deny') or (),
        )
        card = ctx.services.get('card') if isinstance(ctx.services, dict) else None
        upd = float(((card.control('look') or {}).get('units_per_degree') if card else None) or 18.95)
        yaw = (float(getattr(ctx.actuator, 'look_dx_total', 0) or 0.0) / max(1.0, upd)) % 360.0
        vis = ctx.snap.get('vision') if isinstance(ctx.snap, dict) else None
        cvec = getattr(vis, 'cls_vec', None)
        mem = _locked_memory(ctx)
        if verdict.category == 'locked_or_blocked':
            ttl = _num(cfg, 'locked_block_ms', 120_000.0)
            added = mem.mark_locked(yaw, ctx.now_ns, label=verdict.matched_term, cls_vec=cvec, ttl_ms=ttl)
            bb = getattr(ctx, 'bb', None)
            prev_ld = bb.get('locked_door_event') if bb is not None else None
            suppressed = False
            if isinstance(prev_ld, dict):
                py = prev_ld.get('yaw')
                pt = prev_ld.get('t_ns')
                if (isinstance(py, (int, float)) and isinstance(pt, (int, float))
                        and not isinstance(py, bool) and not isinstance(pt, bool)):
                    dyaw = abs(((yaw - float(py) + 180.0) % 360.0) - 180.0)
                    suppressed = dyaw <= 35.0 and 0.0 <= (ctx.now_ns - float(pt)) / 1e6 < 2_500.0
            if bb is not None and not suppressed:
                trigger_bypass = verdict.matched_term != 'skill_check'
                if not trigger_bypass:
                    m_sc = re.search(r'\b(\d{1,2})\s*/\s*(\d{1,2})\b', raw_text)
                    trigger_bypass = bool(
                        m_sc is not None
                        and int(m_sc.group(1)) < int(m_sc.group(2)) <= 30
                        and re.search(r'(?:open|pen|lock|hack|force|breach|body|tech|int|cool|reflex|requires)', raw_text, re.I)
                    )
                if trigger_bypass:
                    bb.set('locked_door_event', {'t_ns': ctx.now_ns, 'yaw': round(yaw, 2), 'label': verdict.matched_term})
            if added and not suppressed:
                ctx.emit('bt', 'prompt_locked_skip', {'text': norm[:48], 'reason': verdict.reason})
            return None
        if not verdict.allow_press:
            return None
        if mem.is_locked(yaw, ctx.now_ns, cls_vec=cvec):
            return None
        if getattr(ctx, 'bb', None) is not None:
            ctx.bb.set('_last_prompt_category', verdict.category)
        return norm
    if not _allowed(norm, cfg):
        return None
    return norm


# ---------------------------------------------------------------- 조건

COMBAT_INTERACT_TERMS = frozenset({
    'jack in', 'connect', 'plug in', 'breach', 'hack', 'override', 'access',
    'open', 'activate', 'unlock', 'call', 'elevator', 'install', 'upload',
    'download', 'detach', 'deposit', 'place',
})
COMBAT_PROMPT_GAP_MS = 3500.0
COMBAT_PROMPT_MAX_TRIES = 4
COMBAT_PROMPT_MAX_DIST_M = 20


def _subgoal_prompt_mode(ctx) -> bool:
    svcs = getattr(ctx, 'services', None)
    return isinstance(svcs, dict) and svcs.get('subgoal_monitor') is not None


def _near_objective_for_prompt(ctx, max_m: int = COMBAT_PROMPT_MAX_DIST_M) -> bool:
    dist = ctx.snap.get('objective_dist') if isinstance(ctx.snap, dict) else None
    if not isinstance(dist, dict):
        return False
    m = dist.get('stable_m')
    t_ns = dist.get('stable_t_ns')
    if not isinstance(m, int) or isinstance(m, bool) or m > max_m:
        return False
    if not (isinstance(t_ns, (int, float)) and not isinstance(t_ns, bool)):
        return False
    dead_ns = ctx.snap.get('death_seen_ns') if isinstance(ctx.snap, dict) else None
    if isinstance(dead_ns, (int, float)) and not isinstance(dead_ns, bool) and float(t_ns) <= float(dead_ns):
        return False
    age_ms = (ctx.now_ns - float(t_ns)) / 1e6
    if 0.0 <= age_ms <= 30_000.0:
        return True
    sigs = getattr(ctx.snap.get('obs'), 'signals', None) or {}
    obj = ctx.snap.get('objective') if isinstance(ctx.snap, dict) else None
    obj_ns = obj.get('t_ns') if isinstance(obj, dict) else None
    same_obj = not (isinstance(obj_ns, (int, float)) and not isinstance(obj_ns, bool) and float(t_ns) < float(obj_ns))
    unlabeled_close = (
        m <= 12
        and same_obj
        and sigs.get('marker_seen') is True
        and sigs.get('marker_dist_m') is None
        and sigs.get('route_visible') is not True
    )
    return unlabeled_close and 0.0 <= age_ms <= 180_000.0


def _prompt_blocked_effective(ctx, cfg: dict, signals: dict) -> bool:
    """Shared safety-gate check for prompt_usable() and PressPrompt._press() (fixes P1-1 after_combat mismatch)."""
    blk = prompt_block(ctx)
    if blk is None:
        return False
    if (blk in ('after_combat', 'threat') and _subgoal_prompt_mode(ctx)
            and signals.get('combat') is not True
            and signals.get('in_vehicle') is not True and _near_objective_for_prompt(ctx)):
        return _explicit_mission_interact(ctx, cfg) is None
    return True


def _explicit_mission_interact(ctx, cfg: dict) -> Optional[str]:
    """Return normalized OCR prompt text ONLY for an explicit high-priority mission_interact verb
    (never loot, dialogue, vehicle_trap, locked, or textless cue)."""
    if cfg.get('semantic') is not True:
        return None
    entry = _prompt_entry(ctx, cfg)
    norm = _usable_text(ctx, cfg, entry)
    if norm is None or entry is None:
        return None
    from agent.perception.prompt_classifier import classify_prompt
    obj = ctx.snap.get('objective') if isinstance(ctx.snap, dict) else None
    qtext = str(obj.get('text') or '') if isinstance(obj, dict) else ''
    verdict = classify_prompt(str(entry.get('text', '')), quest_text=qtext,
                              extra_allow=cfg.get('allow') or (), extra_deny=cfg.get('deny') or ())
    if verdict.category != 'mission_interact' or verdict.matched_term not in COMBAT_INTERACT_TERMS:
        return None
    return norm


def prompt_usable(ctx) -> bool:
    """눌러도 되는 안내가 지금 신선하게 보인다. gameplay이고 전투 중이 아니어야 한다."""
    cfg = _section(ctx, 'prompt')
    if cfg is None:
        return False
    if resolve(ctx.snap, 'belief.state_class') != 'gameplay':
        return False
    signals = getattr(ctx.snap.get('obs'), 'signals', None) or {}
    if signals.get('combat') or _prompt_blocked_effective(ctx, cfg, signals):
        return False
    return _usable_text(ctx, cfg, _prompt_entry(ctx, cfg)) is not None


def combat_prompt_usable(ctx) -> bool:
    """v5.19/v5.20 (subgoal mode): allow instant [F] tap on explicit objective-device OCR prompts
    (e.g. 'Jack in', 'Connect', 'Open') during lingering distant combat when near the objective."""
    if not _subgoal_prompt_mode(ctx):
        return False
    cfg = _section(ctx, 'prompt')
    if cfg is None or resolve(ctx.snap, 'belief.state_class') != 'gameplay':
        return False
    from agent.runtime.mission_combat import _frame_fresh, _hp_dead
    if not _frame_fresh(ctx) or _hp_dead(ctx):
        return False
    bb = getattr(ctx, 'bb', None)
    bel = bb.get('belief') if bb is not None else None
    if bel is not None and getattr(bel, 'state_class', None) != 'gameplay':
        return False
    signals = getattr(ctx.snap.get('obs'), 'signals', None) or {}
    if signals.get('combat') is not True or signals.get('in_vehicle') is True:
        return False
    if signals.get('reticle_state') == 'red' or prompt_block(ctx) == 'in_vehicle':
        return False
    if not _near_objective_for_prompt(ctx):
        return False
    norm = _explicit_mission_interact(ctx, cfg)
    if norm is None:
        return False
    st = bb.get('_combat_prompt') if bb is not None else None
    obj = ctx.snap.get('objective') if isinstance(ctx.snap, dict) else None
    okey = (obj.get('id') or obj.get('text')) if isinstance(obj, dict) else None
    if isinstance(st, dict) and st.get('obj') == okey:
        if int(st.get('tries', 0)) >= COMBAT_PROMPT_MAX_TRIES:
            return False
        last_ns = st.get('last_ns')
        if isinstance(last_ns, (int, float)) and (ctx.now_ns - float(last_ns)) / 1e6 < COMBAT_PROMPT_GAP_MS:
            return False
    return True


def tap_combat_prompt(ctx) -> Status:
    """Non-blocking instant side-tap for verified in-combat mission_interact OCR prompt (always returns FAILURE)."""
    if not combat_prompt_usable(ctx):
        return FAILURE
    cfg = _section(ctx, 'prompt')
    name = cfg.get('control')
    key = _control_key(ctx, name)
    norm = _explicit_mission_interact(ctx, cfg)
    if key is None or norm is None:
        return FAILURE
    obj = ctx.snap.get('objective') if isinstance(ctx.snap, dict) else None
    okey = (obj.get('id') or obj.get('text')) if isinstance(obj, dict) else None
    prev = ctx.bb.get('_combat_prompt')
    tries = (int(prev.get('tries', 0)) + 1) if (isinstance(prev, dict) and prev.get('obj') == okey) else 1
    ctx.bb.set('_combat_prompt', {'obj': okey, 'text': norm, 'tries': tries, 'last_ns': ctx.now_ns})
    if _tap(ctx, name, key, start_talk_hold=False):
        ctx.emit('bt', 'prompt_pressed', {'text': norm, 'tries': tries, 'in_combat': True})
    return FAILURE


CUE = '(cue)'


def _cue_seen(obs) -> bool:
    signals = getattr(obs, 'signals', None) or {}
    return signals.get('prompt_cue') is True


def _cue_key(cfg: Optional[dict], obs) -> str:
    """차단·누름 기록에 쓰는 안내 키 상자 키. prompt.cue_x가 있고 obs.signals.prompt_cue_x가 0..1이면 x 구간을 붙인다."""
    spec = cfg.get('cue_x') if isinstance(cfg, dict) else None
    x = (getattr(obs, 'signals', None) or {}).get('prompt_cue_x')
    if (not isinstance(spec, dict) or not isinstance(x, (int, float)) or isinstance(x, bool) or not 0.0 <= x <= 1.0):
        return CUE
    k = round((x - spec['origin']) / spec['step'])
    return f"(cue@{round((spec['origin'] + k * spec['step']) * 100)})"


def prompt_cue_near(ctx) -> bool:
    """안내 키 상자가 보이고(obs.signals.prompt_cue) 확정 목표 거리가 prompt.cue_m 이하다. gameplay·비전투, '(cue)' 차단 아님."""
    cfg = _section(ctx, 'prompt')
    cue_m = cfg.get('cue_m') if cfg is not None else None
    if not isinstance(cue_m, (int, float)) or isinstance(cue_m, bool):
        return False
    if resolve(ctx.snap, 'belief.state_class') != 'gameplay':
        return False
    obs = ctx.snap.get('obs')
    signals = getattr(obs, 'signals', None) or {}
    if signals.get('combat') or not _cue_seen(obs) or cue_block(ctx) is not None:
        return False
    dist = ctx.snap.get('objective_dist')
    m = dist.get('stable_m') if isinstance(dist, dict) else None
    if not isinstance(m, int) or isinstance(m, bool) or m > cue_m:
        return False
    # v5.3: If semantic mode is on and fresh OCR text says this prompt is locked/vehicle_trap, block cue bypass!
    if cfg.get('semantic') is True:
        entry = _prompt_entry(ctx, cfg)
        if entry is not None:
            raw_t = str(entry.get('text', ''))
            if _chars(_norm(raw_t)) >= _num(cfg, 'min_chars', MIN_CHARS):
                from agent.perception.prompt_classifier import classify_prompt
                obj = ctx.snap.get('objective') if isinstance(ctx.snap, dict) else None
                qtext = str(obj.get('text') or '') if isinstance(obj, dict) else ''
                v = classify_prompt(raw_t, quest_text=qtext, extra_allow=cfg.get('allow') or (), extra_deny=cfg.get('deny') or ())
                if v.category in ('locked_or_blocked', 'vehicle_trap'):
                    return False
        card = ctx.services.get('card') if isinstance(ctx.services, dict) else None
        upd = float(((card.control('look') or {}).get('units_per_degree') if card else None) or 18.95)
        yaw = (float(getattr(ctx.actuator, 'look_dx_total', 0) or 0.0) / max(1.0, upd)) % 360.0
        vis = ctx.snap.get('vision') if isinstance(ctx.snap, dict) else None
        if _locked_memory(ctx).is_locked(yaw, ctx.now_ns, cls_vec=getattr(vis, 'cls_vec', None)):
            return False
    return not _is_blocked(ctx, _cue_key(cfg, obs))


def dialog_text_denied(ctx) -> bool:
    """prompt 영역의 신선한 글자가 deny에 걸린다."""
    cfg = _section(ctx, 'prompt')
    if cfg is None:
        return False
    entry = _prompt_entry(ctx, cfg)
    return entry is not None and _denied(_norm(entry.get('text', '')), cfg)


def choice_repeated(ctx) -> bool:
    """같은 prompt 글자에서 선택지를 repeat_max번 이상 눌렀다."""
    choice = _section(ctx, 'choice')
    prompt = _section(ctx, 'prompt')
    if choice is None or prompt is None:
        return False
    entry = _prompt_entry(ctx, prompt)
    norm = _norm(entry.get('text', '')) if entry is not None else ''
    last = ctx.bb.get('mission_choice')
    if not norm or not isinstance(last, dict) or last.get('text') != norm:
        return False
    count = last.get('count')
    return isinstance(count, (int, float)) and count >= _num(choice, 'repeat_max', REPEAT_MAX)


# ---------------------------------------------------------------- 즉시형 행동

def press_choice(ctx) -> Status:
    """choice.control 키를 한 번 탭하고 mission_choice를 갱신한다(같은 prompt 글자면 count+1, 아니면 1)."""
    choice = _section(ctx, 'choice')
    if choice is None:
        return FAILURE
    name = choice.get('control')
    key = _control_key(ctx, name)
    if key is None or not _tap(ctx, name, key):
        return FAILURE
    prompt = _section(ctx, 'prompt')
    entry = _prompt_entry(ctx, prompt) if prompt is not None else None
    norm = _norm(entry.get('text', '')) if entry is not None else ''
    last = ctx.bb.get('mission_choice')
    same = (bool(norm) and isinstance(last, dict) and last.get('text') == norm
            and isinstance(last.get('count'), int))
    ctx.bb.set('mission_choice', {'text': norm, 'count': last['count'] + 1 if same else 1})
    return SUCCESS


# ---------------------------------------------------------------- 지속형 행동

class PressPrompt:
    """안내 글자를 읽고 카드 control 키를 누른다. 글자가 사라지거나 바뀌면 SUCCESS.

    1. 시작 시각과 마지막 시점 회전(actuator.last_look_ns, 모르면 무시)보다 뒤에 읽은 안내 글자를 기다린다
       (누를 만한 글자가 안 나오고 fresh_ms가 지나면 FAILURE).
    2. 키를 한 번 탭한다(prompt_pressed). 3. 탭 뒤 retry_ms가 지나고 새로 읽은 글자가 같은 글자(정규화)면
       tries만큼 눌렀을 때 blocked[글자]=now+block_ms로 차단(prompt_blocked)하고 FAILURE, 아니면 다시 탭한다.
       retry_ms 뒤의 새 읽기가 retry_ms+fresh_ms 안에 없으면(OCR이 멎음) FAILURE.
    halt 때 누른 키가 있으면 뗀다.
    """

    def __init__(self) -> None:
        self._last_consumed_t_ns: int = -1  # v5.32 P1 / v5.33 P2: int avoids >2^53 ns float precision loss
        self._reset()

    def _reset(self) -> None:
        self._cfg: Optional[dict] = None
        self._name = ''
        self._key: Optional[str] = None
        self._t0 = 0
        self._text = ''
        self._tries = 0
        self._tapped_ns = 0
        self._pressed = False

    def start(self, ctx) -> None:
        self._reset()
        self._t0 = ctx.now_ns
        cfg = _section(ctx, 'prompt')
        if cfg is None:
            return
        name = cfg.get('control')
        key = _control_key(ctx, name)
        if key is None or not isinstance(cfg.get('roi'), str):
            return
        self._cfg, self._name, self._key = cfg, name, key

    def tick(self, ctx) -> Status:
        if self._cfg is None:
            return FAILURE
        if self._tries == 0:
            return self._wait_read(ctx)
        return self._wait_retry(ctx)

    def halt(self, ctx) -> None:
        self._release(ctx)

    def _after(self, ctx, floor_ns: int | float) -> Optional[dict]:
        """floor_ns와 마지막 시점 회전보다 뒤에 읽은 신선한 글자 기록."""
        entry = _prompt_entry(ctx, self._cfg)
        if entry is None or not entry['t_ns'] > floor_ns:
            return None
        looked = getattr(ctx.actuator, 'last_look_ns', None)
        if isinstance(looked, (int, float)) and not entry['t_ns'] > looked:
            return None
        return entry

    def _wait_read(self, ctx) -> Status:
        svcs = getattr(ctx, 'services', None)
        use_sg = isinstance(svcs, dict) and svcs.get('subgoal_monitor') is not None
        # v5.31 I1 / v5.32 P1 (subgoal mode): reuse triggering OCR entry when after last_look_ns,
        # <=600ms fresh, and strictly newer than any previously consumed OCR entry (no halt->start double-tap).
        floor_ns = max(self._t0 - 600_000_000, self._last_consumed_t_ns) if use_sg else self._t0
        entry = self._after(ctx, floor_ns)
        if use_sg and entry is not None and (ctx.now_ns - entry['t_ns']) / 1e6 > 600.0:
            entry = None
        norm = _usable_text(ctx, self._cfg, entry)
        if norm is not None:
            return self._press(ctx, norm, entry_t_ns=entry['t_ns'] if entry is not None else None)
        if (ctx.now_ns - self._t0) / 1e6 >= _num(self._cfg, 'fresh_ms', FRESH_MS):
            return self._end(FAILURE)
        return RUNNING

    def _wait_retry(self, ctx) -> Status:
        retry_ns = _num(self._cfg, 'retry_ms', RETRY_MS) * 1_000_000
        if ctx.now_ns - self._tapped_ns < retry_ns:
            return RUNNING
        entry = self._after(ctx, self._tapped_ns + retry_ns)
        if entry is None:
            timeout_ns = retry_ns + _num(self._cfg, 'fresh_ms', FRESH_MS) * 1_000_000
            return self._end(FAILURE) if ctx.now_ns - self._tapped_ns >= timeout_ns else RUNNING
        if _norm(entry.get('text', '')) != self._text:
            return self._end(SUCCESS)
        if self._tries >= _num(self._cfg, 'tries', TRIES):
            return self._block(ctx)
        return self._press(ctx, self._text, entry_t_ns=entry['t_ns'])

    def _press(self, ctx, norm: str, *, entry_t_ns: Optional[int | float] = None) -> Status:
        # In semantic mode, ONLY dialogue prompts trigger TalkHold's 10s stand-still confirmation;
        # world interacts (Open / Jack In / Pick Up / Elevator) execute without 10s freezes or 60-300s bans.
        is_talk = True
        if isinstance(self._cfg, dict) and self._cfg.get('semantic') is True:
            cat = ctx.bb.get('_last_prompt_category') if getattr(ctx, 'bb', None) is not None else None
            if cat == 'mission_interact':
                is_talk = False
        sigs_p = getattr(ctx.snap.get('obs'), 'signals', None) or {}
        if _prompt_blocked_effective(ctx, self._cfg, sigs_p) or not _tap(ctx, self._name, self._key, start_talk_hold=is_talk):
            return self._end(FAILURE)
        self._pressed = True
        if isinstance(entry_t_ns, int) and not isinstance(entry_t_ns, bool):
            self._last_consumed_t_ns = max(self._last_consumed_t_ns, entry_t_ns)
        elif isinstance(entry_t_ns, float) and math.isfinite(entry_t_ns):
            self._last_consumed_t_ns = max(self._last_consumed_t_ns, int(math.ceil(entry_t_ns)))
        self._text = norm
        self._tries += 1
        self._tapped_ns = ctx.now_ns
        state = ctx.bb.get('mission_prompt')
        blocked = dict(state.get('blocked') or {}) if isinstance(state, dict) else {}
        ctx.bb.set('mission_prompt', {'text': norm, 'tries': self._tries, 'blocked': blocked})
        ctx.bb.set('prompt_active_ns', ctx.now_ns)
        ctx.emit('bt', 'prompt_pressed', {'text': norm, 'tries': self._tries})
        return RUNNING

    def _block(self, ctx) -> Status:
        block_ms = _num(self._cfg, 'block_ms', BLOCK_MS)
        state = ctx.bb.get('mission_prompt')
        blocked = dict(state.get('blocked') or {}) if isinstance(state, dict) else {}
        blocked[self._text] = ctx.now_ns + int(block_ms * 1_000_000)
        ctx.bb.set('mission_prompt', {'text': self._text, 'tries': self._tries, 'blocked': blocked})
        ctx.emit('bt', 'prompt_blocked', {'text': self._text, 'tries': self._tries, 'block_ms': block_ms})
        return self._end(FAILURE)

    def _end(self, status: Status) -> Status:
        self._pressed = False
        return status

    def _release(self, ctx) -> None:
        if self._pressed and self._key is not None:
            ctx.actuator.send(Intent('release', key=self._key, tag=self._name))
        self._pressed = False


class PressPromptCue:
    """안내 키 상자 신호(obs.signals.prompt_cue)를 보고 prompt.control 키를 누른다. 키 상자가 사라지면 SUCCESS.

    1. 시작 시각과 마지막 시점 회전보다 뒤 프레임의 관측에서 키 상자가 보이면 한 번 탭한다(prompt_pressed text '(cue)').
       fresh_ms 안에 그런 관측이 없으면 FAILURE. 2. 탭 뒤 retry_ms가 지난 프레임의 관측에 키 상자가 없으면 SUCCESS,
       아직 있으면 tries까지 다시 탭하고 넘으면 '(cue)'를 block_ms 차단(prompt_blocked)하고 FAILURE.
       retry_ms 뒤 관측이 retry_ms+fresh_ms 안에 없으면 FAILURE.
    """

    def __init__(self) -> None:
        self._cfg: Optional[dict] = None
        self._name = ''
        self._key: Optional[str] = None
        self._t0 = 0
        self._tries = 0
        self._tapped_ns = 0
        self._text = CUE

    def start(self, ctx) -> None:
        self.__init__()
        self._t0 = ctx.now_ns
        cfg = _section(ctx, 'prompt')
        if cfg is None:
            return
        key = _control_key(ctx, cfg.get('control'))
        if key is not None:
            self._cfg, self._name, self._key = cfg, cfg['control'], key

    def halt(self, ctx) -> None:
        pass                                            # 탭만 보내므로 뗄 키가 없다

    def _obs_after(self, ctx, floor_ns: float):
        obs = ctx.snap.get('obs')
        t = getattr(obs, 't_ns', None)
        if not isinstance(t, (int, float)) or not t > floor_ns:
            return None
        looked = getattr(ctx.actuator, 'last_look_ns', None)
        if isinstance(looked, (int, float)) and not t > looked:
            return None
        return obs

    def tick(self, ctx) -> Status:
        if self._cfg is None:
            return FAILURE
        fresh_ns = _num(self._cfg, 'fresh_ms', FRESH_MS) * 1_000_000
        if self._tries == 0:
            obs = self._obs_after(ctx, self._t0)
            if obs is not None and _cue_seen(obs):
                self._text = _cue_key(self._cfg, obs)
                return self._press(ctx)
            return FAILURE if ctx.now_ns - self._t0 >= fresh_ns else RUNNING
        retry_ns = _num(self._cfg, 'retry_ms', RETRY_MS) * 1_000_000
        if ctx.now_ns - self._tapped_ns < retry_ns:
            return RUNNING
        obs = self._obs_after(ctx, self._tapped_ns + retry_ns)
        if obs is None:
            return FAILURE if ctx.now_ns - self._tapped_ns >= retry_ns + fresh_ns else RUNNING
        if not _cue_seen(obs):
            return SUCCESS
        if self._tries >= _num(self._cfg, 'tries', TRIES):
            block_ms = _num(self._cfg, 'block_ms', BLOCK_MS)
            state = ctx.bb.get('mission_prompt')
            blocked = dict(state.get('blocked') or {}) if isinstance(state, dict) else {}
            blocked[self._text] = ctx.now_ns + int(block_ms * 1_000_000)
            ctx.bb.set('mission_prompt', {'text': self._text, 'tries': self._tries, 'blocked': blocked})
            ctx.emit('bt', 'prompt_blocked', {'text': self._text, 'tries': self._tries, 'block_ms': block_ms})
            return FAILURE
        return self._press(ctx)

    def _press(self, ctx) -> Status:
        if cue_block(ctx) is not None or not _tap(ctx, self._name, self._key):
            return FAILURE
        self._tries += 1
        self._tapped_ns = ctx.now_ns
        state = ctx.bb.get('mission_prompt')
        blocked = dict(state.get('blocked') or {}) if isinstance(state, dict) else {}
        ctx.bb.set('mission_prompt', {'text': self._text, 'tries': self._tries, 'blocked': blocked})
        ctx.bb.set('prompt_active_ns', ctx.now_ns)
        ctx.emit('bt', 'prompt_pressed', {'text': self._text, 'tries': self._tries})
        return RUNNING


def register_mission_leaves(registry: Registry) -> None:
    registry.register_condition('prompt_usable', prompt_usable)
    registry.register_condition('combat_prompt_usable', combat_prompt_usable)
    registry.register_action('tap_combat_prompt', tap_combat_prompt, instant=True)
    registry.register_condition('prompt_cue_near', prompt_cue_near)
    registry.register_action('press_prompt_cue', PressPromptCue)
    registry.register_condition('dialog_text_denied', dialog_text_denied)
    registry.register_condition('choice_repeated', choice_repeated)
    registry.register_action('press_prompt', PressPrompt)
    registry.register_action('press_choice', press_choice, instant=True)
