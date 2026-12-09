"""무기 바꾸기(1·2·3)와 재장전(r) BT 잎(카드 mission.weapon, 12-05 Head U6).

  조건  weapon_switch_ready, reload_ready
  행동  switch_weapon(즉시형), tap_reload(즉시형)

탄약 값의 뜻(perception/ammo_hud): ammo_mag는 탄창 수(쌍권총 두 자루면 합), ammo_reserve는 빨간 네 자리 예비다. 따라서 아래의 '탄창 0'은 두 자루가
모두 빈 것이다.

왜 있나: 43차는 두 자루 탄창이 000|000이 된 뒤에도 발사를 163발 눌렀다. U5 탄약이 빈총 발사를 막았지만(ammo_empty면 발사 문이 닫힌다) 그 뒤 쏠 수단이
없어 전투 내내 서 있게 된다. 사용자가 1·2·3(무기 바꾸기)과 r(재장전)을 허용했다(12-05). 그 밖의 키(4~9·0, 마우스 오른쪽, 교전 중 c, 연사
hold, F)는 쓰지 않는다. 두 잎 모두 탭을 보낸 뒤에도 늘 FAILURE를 돌려준다(tap_heal 꼴): task_mission이 같은 틱에 뒤 가지(교전·물러나기·서기)로
넘어가 도는 중인 지속형 잎을 끊지 않는다.

무기 바꾸기(switch_weapon): 아래가 모두 참일 때만 다음 슬롯 키를 tap_ms 탭한다.
- bb.ammo_empty가 True 그 자체(MissionMonitor가 확정한 탄창 0·예비 0), 전투 신호 combat이 True 그 자체인 게임 화면(_can_fire, dying은 게임 화면이
  아니다), 체력으로 죽지 않았다(_hp_dead). 전투 밖 1·2·3은 감시기(main-live)가 끊으므로 이 문과 맞춘다.
- 첫 바꾸기도 프레임이 신선(_frame_fresh)하고 지금 신호 ammo_mag·ammo_reserve가 둘 다 정수 0일 때만 한다. bb.ammo_empty는 HUD가 사라져도 남으므로
  (신호 None이면 지금 비었는지 모른다) 확정만으로 첫 탭을 하지 않는다.
- 한 전투(bb.combat_since_ns로 가른다)에서 keys 수만큼만 바꾼다. 지금 슬롯을 모르니 keys[0]("1")을 들고 있다고 보고 keys 순서대로 다음 슬롯(1이면 2,
  2면 3, 3이면 1)을 누른다. 세 번 눌러 세 슬롯을 다 해 보고도 비면 더 바꾸지 않는다(발사 금지는 mission_combat이 그대로 맡는다).
- 탭 뒤 wait_ms 동안은 다시 바꾸지 않는다(무기 꺼내는 시간). 그 뒤 새 읽기가 여전히 "쏠 수 없음"일 때만 다음 슬롯이다. 새 읽기는 셋 중 하나다.
  (1) bb.ammo_confirmed.t_ns가 마지막 바꾸기 시각보다 늦고 (0, 0). (2) 프레임이 신선하고 지금 관측 신호 ammo_mag·ammo_reserve가 둘 다 0.
  (3) 프레임이 신선한데 두 신호 중 하나라도 정수가 아니다(None): 탄약 HUD가 없는 슬롯(근접 무기 등)이니 쏠 수 없다고 보고 다음 슬롯으로 간다.
  신선한 프레임의 지금 신호가 둘 다 정수이고 (0, 0)이 아니면 (1)이 있어도 멈춘다(쏠 수 있는 슬롯이다).
  (2)가 있는 까닭: MissionMonitor는 확정이 이전 확정과 같은 값이면 t_ns를 새로 쓰지 않는다(mission_monitor._update_ammo의 read == _ammo_conf).
  다음 슬롯도 (0, 0)이면 (1)은 영영 오지 않아 슬롯 2에서 멈춘다. 새 확정이 (0, 0)이 아니면 ammo_empty가 False가 되어 문이 닫힌다(멈춤).
  (3)의 근거: 리뷰 지적 - 근접 무기 슬롯이면 HUD가 없어 이 잎이 멈추고, 남은 ammo_empty 때문에 근접 공격도 막힌다. 근접 슬롯에서 탄약 HUD가 실제로
  사라지는지는 실게임에서 확인하지 못했다. 시도 수 상한(keys 수)은 그대로라 세 번 뒤 멈춘다.
- 블랙보드 bb['combat_weapon'] {'episode', 'slot'(지금 들었다고 보는 키), 'tries'(이 전투에서 누른 수), 'last_ns'(마지막 바꾸기 시각)}: 이 잎만 쓴다.
  episode가 지금 전투와 다르면 새 전투로 보고 0부터 센다. 탭이 거절돼도 수는 센다(되풀이하지 않는다).
- 사건 weapon_switch{from, to, mag, reserve}(src bt): from·to는 키 이름, mag·reserve는 그때 확정 탄약.

재장전(tap_reload): 아래가 모두 참일 때만 reload.key를 tap_ms 한 번 탭한다.
- 게임 화면(전투 신호는 필요 없다), 체력으로 죽지 않았다, 프레임이 신선하다.
- bb.ammo_confirmed가 있고 탄창이 mag_max 이하(기본 0)이고 예비 > 0, 지금 시각이 bb.ammo_reload_until_ns 이후(게임 자동 재장전 대기가 지났다).
- 지금 관측 신호 ammo_mag·ammo_reserve가 확정과 같다. 확정 t_ns는 값이 바뀔 때만 갱신되어 나이로 신선도를 볼 수 없다. 지금 읽기가 확정과 같으면
  확정이 낡지 않았다.
- r은 같은 탄약 확정에 한 번이다: bb['ammo_reload'] {'last_ns', 'confirmed_t_ns'}(이 잎만 쓴다)의 confirmed_t_ns가 지금 확정의 t_ns와 같으면 누르지
  않는다. MissionMonitor는 같은 값이면 t_ns를 갱신하지 않으므로 확정이 새로 바뀌어(t_ns가 달라져) 다시 탄창 0·예비 > 0일 때만 다시 허용한다.
  그때도 마지막 r 뒤 gap_ms가 지나야 한다. 탭이 거절돼도 시각과 확정 t_ns를 남긴다.
- 사건 reload{mag, reserve}(src bt).

카드 mission.weapon {"switch"?: {"keys": ["1","2","3"], "wait_ms": 1500, "tap_ms": 80}, "reload"?: {"key": "r", "gap_ms": 3000, "tap_ms": 80,
"mag_max": 0}, "note"}. switch를 지우면 바꾸기만, reload를 지우면 재장전만, weapon을 지우면 둘 다 꺼진다(트리에도 가지가 없다). 키는 controls에 두지 않는다
(slm_only.action_list가 controls의 키 있는 조작을 모두 SLM 행동으로 내놓는다, fire_key·heal 키와 같은 까닭).
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from agent.contracts import Intent, Status
from agent.runtime.mission_combat import _can_fire, _finite, _frame_fresh, _hp_dead, _in_gameplay, _pos, _signals

SUCCESS, FAILURE = Status.SUCCESS, Status.FAILURE

SWITCH_KEYS = ('1', '2', '3')
NON_RANGED_CLASSES = frozenset({'melee', 'knife', 'blade', 'blunt', 'fists', 'unarmed'})
MELEE_BB_KEY = 'combat_weapon_melee'
EMPTY_MELEE_BB_KEY = '_weapon_empty_melee'
EMPTY_NO_HUD_SETTLE_MS = 400.0
MELEE_NO_HUD_MS = 2500.0
MELEE_AMMO_RECENT_MS = 5000.0
MELEE_RETRY_GAP_MS = 4000.0
MELEE_NONE_GRACE_MS = 1200.0
MELEE_NO_HUD_STREAK = 4
MELEE_RANGED_MEMORY_MS = 15000.0
MELEE_MAX_CYCLES = 2
EMPTY_RETRY_GAP_MS = 15000.0
EMPTY_EXTRA_RETRIES = 3
SWITCH_SETTLE_MS = 600.0
DEFAULT_WAIT_MS = 1500.0
DEFAULT_TAP_MS = 80.0
RELOAD_KEY = 'r'
DEFAULT_RELOAD_GAP_MS = 3000.0
DEFAULT_MAG_MAX = 0


def _weapon(ctx) -> Optional[dict]:
    card = ctx.services.get('card')
    mission_fn = getattr(card, 'mission', None)
    mission = mission_fn() if callable(mission_fn) else None
    clause = mission.get('weapon') if isinstance(mission, dict) else None
    return clause if isinstance(clause, dict) else None


def _switch_spec(ctx) -> Optional[dict]:
    """mission.weapon.switch 절(빠진 값은 기본값). 절이 없으면 None."""
    weapon = _weapon(ctx)
    clause = weapon.get('switch') if weapon is not None else None
    if not isinstance(clause, dict):
        return None
    keys = clause.get('keys')
    if not (isinstance(keys, list) and keys and all(k in SWITCH_KEYS for k in keys)):
        keys = list(SWITCH_KEYS)
    return {'keys': list(keys), 'wait_ms': _pos(clause, 'wait_ms', DEFAULT_WAIT_MS),
            'tap_ms': int(_pos(clause, 'tap_ms', DEFAULT_TAP_MS))}


def _reload_spec(ctx) -> Optional[dict]:
    """mission.weapon.reload 절(빠진 값은 기본값). 절이 없으면 None."""
    weapon = _weapon(ctx)
    clause = weapon.get('reload') if weapon is not None else None
    if not isinstance(clause, dict):
        return None
    mag_max = clause.get('mag_max', DEFAULT_MAG_MAX)
    tac_raw = clause.get('tactical_frac')
    tac_idle = _pos(clause, 'tactical_idle_ms', 1500.0)
    # Also read opt-in mission.combat.tactical_reload so mission.weapon.reload keeps its exact 4-key contract
    if tac_raw is None:
        card = ctx.services.get('card') if isinstance(getattr(ctx, 'services', None), dict) else None
        mission = card.mission() if (card is not None and callable(getattr(card, 'mission', None))) else None
        csec = mission.get('combat') if isinstance(mission, dict) else None
        tsec = csec.get('tactical_reload') if isinstance(csec, dict) else None
        if isinstance(tsec, dict):
            tac_raw = tsec.get('frac')
            tac_idle = _pos(tsec, 'idle_ms', tac_idle)
    tac_frac = float(tac_raw) if _finite(tac_raw) and 0.0 < float(tac_raw) <= 0.8 else 0.0
    return {'key': RELOAD_KEY, 'gap_ms': _pos(clause, 'gap_ms', DEFAULT_RELOAD_GAP_MS),
            'tap_ms': int(_pos(clause, 'tap_ms', DEFAULT_TAP_MS)),
            'mag_max': mag_max if _finite(mag_max) and mag_max >= 0 else DEFAULT_MAG_MAX,
            'tactical_frac': tac_frac,
            'tactical_idle_ms': tac_idle}


def _episode(ctx) -> Optional[int]:
    since = ctx.bb.get('combat_since_ns') if getattr(ctx, 'bb', None) is not None else None
    return int(since) if _finite(since) else None


def _confirmed(ctx) -> Optional[dict]:
    """MissionMonitor의 확정 탄약. 없거나 모양이 틀리면 None."""
    conf = ctx.bb.get('ammo_confirmed') if getattr(ctx, 'bb', None) is not None else None
    if isinstance(conf, dict) and _finite(conf.get('mag')) and _finite(conf.get('reserve')):
        return conf
    return None


def _norm_weapon_class(val: Any) -> Optional[str]:
    if not isinstance(val, str):
        return None
    s = val.strip().lower()
    return s or None


def _is_ranged_equipped(signals: Any, pair: Optional[tuple]) -> bool:
    """True when the current slot is a usable ranged weapon (non-empty ammo HUD or confirmed ranged class)."""
    if pair is not None and _both_int(pair):
        return not (pair[0] == 0 and pair[1] == 0)
    wcls = _norm_weapon_class(signals.get('weapon_class') if isinstance(signals, Mapping) else None)
    return wcls is not None and wcls not in NON_RANGED_CLASSES and wcls != 'unknown'


def _melee_state(ctx, spec: dict, episode: int) -> dict:
    """Track non-ranged combat weapon cycling separately so bb['combat_weapon'] schema stays exact.
    Initializes slot to keys[-1] so the first switch tries keys[0] ('1', primary ranged slot)."""
    state = ctx.bb.get(MELEE_BB_KEY)
    if not isinstance(state, dict) or state.get('episode') != episode:
        return {'episode': episode, 'slot': spec['keys'][-1], 'tries': 0, 'last_ns': None}
    return dict(state)


def _state(ctx, spec: dict, episode: int) -> dict:
    """지금 전투의 바꾸기 기록. 다른 전투의 기록이면 새로 시작한다(슬롯은 keys[0]을 들고 있다고 본다)."""
    state = ctx.bb.get('combat_weapon')
    if not isinstance(state, dict) or state.get('episode') != episode:
        start_slot = spec['keys'][0]
        mstate = ctx.bb.get(MELEE_BB_KEY)
        if isinstance(mstate, dict) and mstate.get('episode') == episode and mstate.get('slot') in spec['keys']:
            start_slot = mstate['slot']
        return {'episode': episode, 'slot': start_slot, 'tries': 0, 'last_ns': None}
    return dict(state)


def _fresh_pair(ctx) -> Optional[tuple]:
    """프레임이 신선하면 지금 신호 (ammo_mag, ammo_reserve)(없으면 None 값), 낡았으면 None."""
    if not _frame_fresh(ctx):
        return None
    signals = _signals(ctx)
    return signals.get('ammo_mag'), signals.get('ammo_reserve')


def _both_int(pair: tuple) -> bool:
    return _finite(pair[0]) and _finite(pair[1])


def _new_empty_read(ctx, last_ns: Any, conf: dict) -> bool:
    """마지막 바꾸기 뒤의 새 읽기가 "쏠 수 없음"이다. 신선한 프레임의 지금 신호가 정수 둘이면 (0, 0)일 때만 참(아니면 쏠 수 있다). 그렇지 않으면
    마지막 바꾸기보다 늦은 확정이 (0, 0)이거나, 신선한 프레임에서 신호가 정수가 아니다(탄약 HUD 없는 슬롯)."""
    pair = _fresh_pair(ctx)
    if pair is not None and _both_int(pair):
        return pair[0] == 0 and pair[1] == 0
    if _finite(conf.get('t_ns')) and conf['t_ns'] > last_ns and conf['mag'] == 0 and conf['reserve'] == 0:
        return True
    return pair is not None


def _is_melee_slot(signals: Any, pair: Optional[tuple]) -> bool:
    """True when a confirmed melee/non-ranged weapon is currently drawn without an ammo counter."""
    if not isinstance(signals, Mapping) or signals.get('weapon_drawn') is not True:
        return False
    if pair is not None and _both_int(pair):
        return False
    wcls = _norm_weapon_class(signals.get('weapon_class'))
    return wcls in NON_RANGED_CLASSES


def _is_no_hud_drawn(signals: Any, pair: Optional[tuple]) -> bool:
    """True when a weapon is drawn with neither a matched class nor an ammo counter (e.g. untemplated melee)."""
    if not isinstance(signals, Mapping) or signals.get('weapon_drawn') is not True:
        return False
    if pair is None or pair[0] is not None or pair[1] is not None:
        return False
    return _norm_weapon_class(signals.get('weapon_class')) is None


def _remember_empty_melee(ctx, episode: int, slot: str, confirmed: bool) -> None:
    prev = ctx.bb.get(EMPTY_MELEE_BB_KEY)
    if (isinstance(prev, Mapping) and prev.get('episode') == episode
            and prev.get('confirmed') is True and not confirmed):
        return
    ctx.bb.set(EMPTY_MELEE_BB_KEY, {'episode': episode, 'slot': slot, 'confirmed': bool(confirmed)})


def _saved_empty_melee_slot(ctx, episode: int, keys: list[str]) -> Optional[str]:
    prev = ctx.bb.get(EMPTY_MELEE_BB_KEY)
    if isinstance(prev, Mapping) and prev.get('episode') == episode:
        s = prev.get('slot')
        if isinstance(s, str) and s in keys:
            return s
    return None


def _holding_remembered_melee(
    ctx, episode: int, slot: str, signals: Any, pair: Optional[tuple], *, require_confirmed: bool = False,
) -> bool:
    """True when slot was already observed as melee this episode and current frame is NOT confirmed empty ranged.

    Blocks 1-frame heal/dodge/stagger flickers (weapon_drawn!=True, weapon_class=None/'unknown', partial OCR)
    from dropping a live melee fallback slot back onto an empty pistol (v5.24 reviewer P1 fix).
    """
    prev = ctx.bb.get(EMPTY_MELEE_BB_KEY)
    if not (isinstance(prev, Mapping) and prev.get('episode') == episode and prev.get('slot') == slot):
        return False
    if pair is not None and _both_int(pair):
        return False  # Explicit ammo digits visible -> ranged weapon (e.g. swallowed switch tap)
    wcls = _norm_weapon_class(signals.get('weapon_class') if isinstance(signals, Mapping) else None)
    if wcls is not None and wcls not in NON_RANGED_CLASSES and wcls != 'unknown':
        return False  # Confirmed ranged weapon icon visible
    if prev.get('confirmed') is True:
        return True
    return (not require_confirmed) and pair is not None and pair[0] is None and pair[1] is None


def _empty_switch_ready(ctx, spec: dict, episode: int) -> bool:
    if ctx.bb.get('ammo_empty') is not True:
        return False
    state = _state(ctx, spec, episode)
    n_keys = len(spec['keys'])
    last = state.get('last_ns')
    use_sg = _subgoal_mode(ctx)
    if state['tries'] >= n_keys:
        # v5.18/v5.23/v5.24 (subgoal mode): stay on a confirmed melee weapon once all ranged slots are empty;
        # ignore 1-frame heal/dodge HUD flickers while holding remembered melee slot; otherwise 15s re-check.
        if not use_sg or state['tries'] >= n_keys + EMPTY_EXTRA_RETRIES:
            return False
        if not (_finite(last) and (ctx.now_ns - last) / 1e6 >= EMPTY_RETRY_GAP_MS):
            return False
        pair = _fresh_pair(ctx)
        if pair is None:
            return False
        sigs = _signals(ctx)
        if _is_melee_slot(sigs, pair):
            _remember_empty_melee(ctx, episode, state['slot'], True)
            return False
        if _holding_remembered_melee(ctx, episode, state['slot'], sigs, pair, require_confirmed=True):
            return False
        # P2-1 fix: do NOT switch off a newly reloaded/non-empty slot during the 1-frame pre-confirm window
        return not (_both_int(pair) and (pair[0] > 0 or pair[1] > 0))
    if not _finite(last):
        pair = _fresh_pair(ctx)
        return pair is not None and _both_int(pair) and pair[0] == 0 and pair[1] == 0
    elapsed_ms = (ctx.now_ns - last) / 1e6
    conf = _confirmed(ctx)
    if conf is None or elapsed_ms < spec['wait_ms']:
        return False
    if use_sg:
        pair = _fresh_pair(ctx)
        sigs = _signals(ctx)
        if pair is not None:
            is_conf_melee = _is_melee_slot(sigs, pair)
            is_untemp_melee = _is_no_hud_drawn(sigs, pair)
            if is_conf_melee:
                _remember_empty_melee(ctx, episode, state['slot'], True)
                if state['tries'] == n_keys - 1:
                    return False  # All slots checked and no ranged ammo found: keep melee equipped!
            elif is_untemp_melee:
                if elapsed_ms < spec['wait_ms'] + EMPTY_NO_HUD_SETTLE_MS:
                    return False  # Allow draw/template settle before classifying as untemplated melee
                _remember_empty_melee(ctx, episode, state['slot'], False)
                if state['tries'] == n_keys - 1:
                    return False
            elif state['tries'] == n_keys - 1 and _holding_remembered_melee(ctx, episode, state['slot'], sigs, pair):
                return False  # P1 fix: keep melee through brief heal/dodge/stagger HUD flicker
    return _new_empty_read(ctx, last, conf)


def _subgoal_mode(ctx) -> bool:
    svcs = getattr(ctx, 'services', None)
    return isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None


def _no_hud_confirmed(ctx, episode: int) -> bool:
    """Require MELEE_NO_HUD_STREAK distinct frames without ranged/ammo HUD (blocks 1-frame ADS/muzzle flicker)."""
    from agent.runtime.mission_ads import ads_active
    if ads_active(ctx):
        return False
    ranged_ns = ctx.bb.get('_weapon_ranged_ns')
    if _finite(ranged_ns) and float(ranged_ns) >= episode and (ctx.now_ns - float(ranged_ns)) / 1e6 < MELEE_RANGED_MEMORY_MS:
        return False
    fid = getattr(ctx.snap.get('obs'), 'frame_id', None)
    if fid is None:
        return False
    tr = ctx.bb.get('_weapon_no_hud')
    prev_t = tr.get('t_ns') if isinstance(tr, dict) else None
    gap_stale = not (_finite(prev_t) and 0.0 <= (ctx.now_ns - float(prev_t)) / 1e6 <= 2500.0)
    if not isinstance(tr, dict) or tr.get('episode') != episode or gap_stale:
        n = 1
    elif tr.get('fid') == fid:
        n = int(tr.get('n', 1))
    else:
        n = int(tr.get('n', 0)) + 1
    ctx.bb.set('_weapon_no_hud', {'episode': episode, 'fid': fid, 'n': n, 't_ns': ctx.now_ns})
    return n >= MELEE_NO_HUD_STREAK


def _melee_switch_ready(ctx, spec: dict, episode: int) -> bool:
    """Switch off a melee/no-ammo weapon in active combat until a ranged slot with ammo is equipped."""
    if ctx.bb.get('ammo_empty') is True:
        return False
    pair = _fresh_pair(ctx)
    if pair is None:
        return False
    signals = _signals(ctx)
    use_sg = _subgoal_mode(ctx)
    if _is_ranged_equipped(signals, pair):
        if use_sg:
            ctx.bb.set('_weapon_ranged_ns', ctx.now_ns)
            ctx.bb.set('_weapon_no_hud', {'episode': episode, 'fid': None, 'n': 0})
        return False
    state = _melee_state(ctx, spec, episode)
    n_keys = len(spec['keys'])
    if state['tries'] >= n_keys * MELEE_MAX_CYCLES:
        return False
    wcls = _norm_weapon_class(signals.get('weapon_class'))
    is_non_ranged = wcls in NON_RANGED_CLASSES
    last = state.get('last_ns')
    if not _finite(last):
        if _both_int(pair):
            return False
        if is_non_ranged:
            return True
        if signals.get('weapon_drawn') is True and wcls is None and pair[0] is None and pair[1] is None:
            if (ctx.now_ns - episode) / 1e6 < MELEE_NO_HUD_MS:
                return False
            conf = _confirmed(ctx)
            if conf is not None and _finite(conf.get('t_ns')) and (ctx.now_ns - conf['t_ns']) / 1e6 < MELEE_AMMO_RECENT_MS:
                return False
            if use_sg:
                if conf is not None and (conf['mag'] > 0 or conf['reserve'] > 0) and _finite(conf.get('t_ns')) and float(conf['t_ns']) >= episode:
                    if (ctx.now_ns - float(conf['t_ns'])) / 1e6 < MELEE_RANGED_MEMORY_MS:
                        return False
                if not _no_hud_confirmed(ctx, episode):
                    return False
            return True
        return False
    need_wait = max(spec['wait_ms'], MELEE_RETRY_GAP_MS) if state['tries'] == n_keys else spec['wait_ms']
    elapsed_ms = (ctx.now_ns - last) / 1e6
    if elapsed_ms < need_wait:
        return False
    if is_non_ranged:
        return True
    if _both_int(pair):
        return pair[0] == 0 and pair[1] == 0
    # Guard against 1-frame weapon_class=None flicker long after a ranged weapon was already equipped:
    # bare wcls=None only continues cycling inside the immediate post-switch verification window.
    if not (wcls is None and elapsed_ms <= need_wait + MELEE_NONE_GRACE_MS):
        return False
    return _no_hud_confirmed(ctx, episode) if use_sg else True


def weapon_switch_settling(ctx, window_ms: float = SWITCH_SETTLE_MS) -> bool:
    """True shortly after a weapon-switch key tap so skills do not interrupt the equip animation."""
    bb = getattr(ctx, 'bb', None)
    if bb is None:
        return False
    for key in ('combat_weapon', MELEE_BB_KEY):
        state = bb.get(key)
        if isinstance(state, dict) and _finite(state.get('last_ns')):
            elapsed = (ctx.now_ns - state['last_ns']) / 1e6
            if 0.0 <= elapsed < window_ms:
                return True
    return False


def weapon_switch_ready(ctx) -> bool:
    """카드에 mission.weapon.switch가 있고, 전투 신호 True인 게임 화면 + 체력 0 아님이며:
    (a) 탄약 없음 확정(ammo_empty) 상태에서 keys 수만큼 아직 안 눌렀거나,
    (b) 근접/비원거리 무기(weapon_class in NON_RANGED_CLASSES) 또는 탄약 HUD 없는 무기 지속 장착 상태다."""
    spec, episode = _switch_spec(ctx), _episode(ctx)
    if spec is None or episode is None:
        return False
    if not _can_fire(ctx) or _hp_dead(ctx):
        return False
    if _subgoal_mode(ctx) and (
        (isinstance(getattr(ctx, 'snap', None), Mapping) and ctx.snap.get('input_rest') is True)
        or (getattr(ctx, 'bb', None) is not None and ctx.bb.get('input_rest') is True)
    ):
        return False
    return _empty_switch_ready(ctx, spec, episode) or _melee_switch_ready(ctx, spec, episode)


def switch_weapon(ctx) -> Status:
    """다음 슬롯 키를 탭한다(문은 weapon_switch_ready와 같다). 수·시각을 먼저 기록해 거절돼도 되풀이하지 않는다.
    사건 weapon_switch{from, to, mag, reserve}. 탭을 보낸 뒤에도 늘 FAILURE다(곁가지: 뒤 가지의 지속형 잎을 끊지 않는다)."""
    spec, episode = _switch_spec(ctx), _episode(ctx)
    if spec is None or episode is None or not _can_fire(ctx) or _hp_dead(ctx):
        return FAILURE
    use_sg = _subgoal_mode(ctx)
    if use_sg and (
        (isinstance(getattr(ctx, 'snap', None), Mapping) and ctx.snap.get('input_rest') is True)
        or (getattr(ctx, 'bb', None) is not None and ctx.bb.get('input_rest') is True)
    ):
        return FAILURE
    if _empty_switch_ready(ctx, spec, episode):
        bb_key = 'combat_weapon'
        state = _state(ctx, spec, episode)
    elif _melee_switch_ready(ctx, spec, episode):
        bb_key = MELEE_BB_KEY
        state = _melee_state(ctx, spec, episode)
    else:
        return FAILURE
    keys = spec['keys']
    slot = state['slot']
    saved_melee = _saved_empty_melee_slot(ctx, episode, keys) if (use_sg and bb_key == 'combat_weapon') else None
    if bb_key == 'combat_weapon' and state['tries'] >= len(keys):
        pair = _fresh_pair(ctx)
        is_zero_pair = pair is not None and _both_int(pair) and pair[0] == 0 and pair[1] == 0
        if saved_melee is not None and (saved_melee != slot or is_zero_pair):
            target = saved_melee  # Also re-press saved_melee immediately if prior return tap was swallowed
        elif is_zero_pair and slot in keys and len(keys) > 1:
            target = keys[(keys.index(slot) + 1) % len(keys)]  # Full round-robin across all slots (P2-1)
        else:
            target = keys[0]
    elif bb_key == 'combat_weapon' and use_sg and state['tries'] == len(keys) - 1 and saved_melee is not None and saved_melee != slot:
        target = saved_melee  # Return to remembered melee slot after final ranged slot proved empty
    else:
        target = keys[(keys.index(slot) + 1) % len(keys)] if slot in keys else keys[0]
    state.update(slot=target, tries=state['tries'] + 1, last_ns=ctx.now_ns)
    ctx.bb.set(bb_key, state)
    if bb_key == MELEE_BB_KEY:
        ctx.bb.set('_weapon_no_hud', {'episode': episode, 'fid': None, 'n': 0, 't_ns': ctx.now_ns})
    conf = _confirmed(ctx) or {}
    if ctx.actuator.send(Intent('tap', key=target, ms=spec['tap_ms'], tag='weapon')):
        ctx.emit('bt', 'weapon_switch', {'from': slot, 'to': target, 'mag': conf.get('mag'), 'reserve': conf.get('reserve')})
    return FAILURE


def _safe_reload_gameplay(ctx) -> bool:
    """Require live gameplay on both snap and bb.belief before emitting watchdog-restricted 'r'."""
    if not _in_gameplay(ctx):
        return False
    bb = getattr(ctx, 'bb', None)
    bel = bb.get('belief') if bb is not None else None
    if bel is not None and getattr(bel, 'state_class', None) != 'gameplay':
        return False
    return True


def reload_ready(ctx) -> bool:
    """카드에 mission.weapon.reload가 있고, 신선한 게임 화면에서 체력 0이 아니고, 확정 탄창이 mag_max 이하·예비 > 0이고, 게임 자동 재장전 대기가
    지났고, 지금 신호가 확정과 같고, 이 확정(t_ns)에 아직 r을 안 눌렀고, 마지막 r 뒤 gap_ms가 지났다."""
    spec = _reload_spec(ctx)
    if spec is None or not _safe_reload_gameplay(ctx) or _hp_dead(ctx) or not _frame_fresh(ctx):
        return False
    conf = _confirmed(ctx)
    if conf is None or conf['reserve'] <= 0:
        return False
    signals = _signals(ctx)
    svcs = getattr(ctx, 'services', None)
    use_sg = isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None
    # Track highest observed magazine size per weapon slot for opt-in tactical reloads (v5.5/v5.16)
    need_reload = conf['mag'] <= spec['mag_max']
    if not need_reload and spec['tactical_frac'] > 0.0 and conf['mag'] > 0:
        wstate = ctx.bb.get('combat_weapon')
        mstate = ctx.bb.get(MELEE_BB_KEY)
        slot_src = wstate if isinstance(wstate, dict) else (mstate if isinstance(mstate, dict) else {})
        if isinstance(wstate, dict) and isinstance(mstate, dict):
            slot_src = mstate if (mstate.get('last_ns') or -1) > (wstate.get('last_ns') or -1) else wstate
        slot = str(slot_src.get('slot', '1'))
        ep = _episode(ctx)
        snap = ctx.snap if isinstance(ctx.snap, dict) else {}
        dead_ns = snap.get('death_seen_ns')
        peaks_box = ctx.bb.get('weapon_mag_peaks')
        # v5.16/v5.20: Preserve magazine peak across combat_end (ep -> None), reset on death/respawn (P2-2)
        if isinstance(peaks_box, dict) and peaks_box.get('_dead') == dead_ns:
            prev_ep = peaks_box.get('_ep')
            if ep is not None and prev_ep is not None and prev_ep != ep and not use_sg:
                peaks: dict[str, Any] = {'_ep': ep, '_dead': dead_ns}
            else:
                peaks = dict(peaks_box)
                if ep is not None:
                    peaks['_ep'] = ep
        else:
            peaks = {'_ep': ep, '_dead': dead_ns}
        prev_peak = int(peaks.get(slot, 0) or 0)
        cur_mag = int(conf['mag'])
        if cur_mag > prev_peak and cur_mag <= 200:
            peaks[slot] = cur_mag
            ctx.bb.set('weapon_mag_peaks', peaks)
            prev_peak = cur_mag
        if prev_peak >= 4:
            in_combat = signals.get('combat') is True
            if use_sg:
                from agent.perception.depth import cover_cues, depth_cues
                at_cover = cover_cues(snap, ctx.now_ns).get('at_cover') is True
                front_blk = depth_cues(snap, ctx.now_ns).get('front_blocked') is True
            else:
                at_cover = (snap.get('at_cover') is True) or (ctx.bb.get('at_cover') is True)
                front_blk = (snap.get('front_blocked') is True) or (ctx.bb.get('front_blocked') is True)
            last_fire = ctx.bb.get('combat_fire_ns')
            idle_ok = (not _finite(last_fire)) or ((ctx.now_ns - float(last_fire)) / 1e6 >= spec['tactical_idle_ms'])
            ret = signals.get('reticle_state')
            fh = ctx.bb.get('fire_hold')
            firing_now = isinstance(fh, Mapping) and fh.get('active') is True
            oob_frac = max(spec['tactical_frac'], 0.60) if use_sg else spec['tactical_frac']
            if not in_combat and idle_ok and cur_mag <= max(2, int(prev_peak * oob_frac)):
                need_reload = True
            elif in_combat and idle_ok and not firing_now and ret != 'red':
                if at_cover and cur_mag <= max(2, int(prev_peak * spec['tactical_frac'])):
                    need_reload = True
                elif (use_sg and (front_blk or (ret == 'cyan' and signals.get('enemy_seen') is not True))
                      and cur_mag <= max(2, int(prev_peak * 0.28))):
                    need_reload = True
    if not need_reload:
        return False
    until = ctx.bb.get('ammo_reload_until_ns')
    if _finite(until) and ctx.now_ns < until:
        return False
    if signals.get('ammo_mag') != conf['mag'] or signals.get('ammo_reserve') != conf['reserve']:
        return False
    last = ctx.bb.get('ammo_reload')
    if not isinstance(last, dict):
        return True
    if last.get('confirmed_t_ns') == conf.get('t_ns'):
        return False
    last_ns = last.get('last_ns')
    return not _finite(last_ns) or (ctx.now_ns - last_ns) / 1e6 >= spec['gap_ms']


def tap_reload(ctx) -> Status:
    """reload.key를 탭한다(문은 reload_ready와 같다). 시각·확정 t_ns를 먼저 기록해 거절돼도 같은 확정에는 되풀이하지 않는다.
    사건 reload{mag, reserve}. 탭을 보낸 뒤에도 늘 FAILURE다."""
    if not reload_ready(ctx):
        return FAILURE
    spec = _reload_spec(ctx)
    conf = _confirmed(ctx)
    ctx.bb.set('ammo_reload', {'last_ns': ctx.now_ns, 'confirmed_t_ns': conf.get('t_ns')})
    if ctx.actuator.send(Intent('tap', key=spec['key'], ms=spec['tap_ms'], tag='reload')):
        ctx.emit('bt', 'reload', {'mag': conf['mag'], 'reserve': conf['reserve']})
    return FAILURE


def register_weapon_leaves(registry: Any) -> None:
    registry.register_condition('weapon_switch_ready', weapon_switch_ready)
    registry.register_action('switch_weapon', switch_weapon, instant=True)
    registry.register_condition('reload_ready', reload_ready)
    registry.register_action('tap_reload', tap_reload, instant=True)
