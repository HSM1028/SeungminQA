"""Semantic world-interaction prompt classifier & locked-door visual blacklist (v5.3).

Understands general first-person RPG/shooter ``[F]`` prompts across the entire game rather than
hardcoding a single mission's 3 dialogue verbs:
  - ``mission_interact``: doors, terminals, elevators, switches, pickups, objective devices
  - ``dialogue_choice``: NPC talk / continue / conversation choices
  - ``locked_or_blocked``: locked doors, unpowered shutters, unmet skill-check doors
  - ``vehicle_trap``: vehicles / storage / vendors / rest props (blocked unless active quest asks for them)
  - ``unknown``: empty or unclassifiable OCR snippet

Also provides ``LockedPromptMemory`` to immediately blacklist a locked/unpowered door by
``(yaw_deg, optional visual CLS embedding)`` so the agent stops spamming ``[F]`` on the same door.

100% game-agnostic (C5 clean).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

DIALOGUE_TERMS: tuple[str, ...] = (
    'continue', 'conversation', 'talk', 'speak', 'ask', 'reply', 'answer', 'listen', 'greet',
)

INTERACT_TERMS: tuple[str, ...] = (
    'open', 'jack in', 'connect', 'plug in', 'breach', 'hack', 'override', 'access',
    'elevator', 'call', 'enter', 'turn on', 'turn off', 'activate', 'deactivate',
    'unlock', 'use', 'press', 'pull', 'push', 'switch', 'lever', 'button', 'panel',
    'pick up', 'take', 'grab', 'collect', 'loot', 'read', 'inspect', 'examine',
    'search', 'detach', 'install', 'upload', 'download', 'place', 'deposit',
    'scan', 'climb', 'descend', 'wait', 'answer call', 'knock', 'ring',
)

# Narrow OCR-typo aliases for high-priority interaction verbs (checked strictly after deny/locked/trap terms).
INTERACT_OCR_ALIASES: tuple[tuple[str, str], ...] = (
    ('jackin', 'jack in'),
    ('jock in', 'jack in'),
    ('jack ln', 'jack in'),
    ('jack 1n', 'jack in'),
    ('conneet', 'connect'),
    ('connedt', 'connect'),
    ('cornect', 'connect'),
    ('plug ln', 'plug in'),
    ('plug 1n', 'plug in'),
)

LOCKED_TERMS: tuple[str, ...] = (
    'locked', 'unpowered', 'no power', 'unauthorized', 'access denied', 'offline',
    'disabled', 'inaccessible', 'blocked', 'jammed', 'broken', 'sealed',
    'requires', 'keycard required', 'authorization required', 'cannot open',
    'force open', 'technical ability',
)

VEHICLE_TRAP_TERMS: tuple[str, ...] = (
    'ride', 'get in', 'drive', 'steal', 'enter vehicle', 'summon',
    'open trunk', 'trunk', 'stash', 'wardrobe', 'shower', 'sleep',
    'look in mirror', 'mirror', 'drop point', 'vending', 'buy', 'sell',
    'fast travel', 'sit on bench', 'distract',
)

QUEST_VEHICLE_VERBS: tuple[str, ...] = (
    'drive', 'ride', 'get in', 'get into', 'enter the car', 'enter the vehicle',
    'enter the bike', 'steal the car', 'steal the vehicle', 'take the car',
    'hop in', 'board the', 'park the', 'escape in',
)

_WS_RE = re.compile(r'\s+')
_SKILL_CHECK_RE = re.compile(
    r'\b\d+\s*/\s*\d+\b'
    r'|\[\s*(body|tech|technical|int|intelligence|cool|reflex)\s*\d*\s*\]'
    r'|\b(body|tech|technical|intelligence|cool|reflex)\s+\d+\b'
)


@dataclass(frozen=True)
class PromptVerdict:
    """Structured semantic classification for an on-screen interaction prompt."""

    category: str          # 'mission_interact' | 'dialogue_choice' | 'locked_or_blocked' | 'vehicle_trap' | 'unknown'
    allow_press: bool
    matched_term: str
    normalized: str
    reason: str


def normalize_prompt(text: Any) -> str:
    if not isinstance(text, str):
        return ''
    s = text.strip().lower()
    if not s:
        return ''
    return _WS_RE.sub(' ', s)


def _match_any(norm: str, terms: Sequence[str]) -> Optional[str]:
    """Match whole words/phrases using word boundaries so e.g. 'override' never matches 'ride'."""
    for term in terms:
        t = term.strip().lower()
        if not t:
            continue
        if re.search(rf'(?<![0-9a-z]){re.escape(t)}(?![0-9a-z])', norm):
            return t
    return None


def quest_wants_vehicle(quest_text: Any) -> bool:
    q = normalize_prompt(quest_text)
    if not q:
        return False
    return _match_any(q, QUEST_VEHICLE_VERBS) is not None


def classify_prompt(
    text: Any,
    *,
    quest_text: Any = '',
    red_locked_hint: bool = False,
    extra_allow: Sequence[str] = (),
    extra_deny: Sequence[str] = (),
) -> PromptVerdict:
    """Classify an OCR interaction prompt string into a semantic action decision."""
    norm = normalize_prompt(text)
    if not norm:
        return PromptVerdict('unknown', False, '', '', 'empty')

    # 1. Explicit red locked/unmet cue or locked/skill-check keywords ALWAYS block pressing
    if red_locked_hint:
        return PromptVerdict('locked_or_blocked', False, 'red_icon', norm, 'red_locked_icon')
    lk = _match_any(norm, LOCKED_TERMS)
    if lk is not None or _SKILL_CHECK_RE.search(norm):
        term = lk or 'skill_check'
        return PromptVerdict('locked_or_blocked', False, term, norm, f'locked:{term}')

    # 2. Extra card-level deny terms
    dn = _match_any(norm, extra_deny)
    if dn is not None:
        return PromptVerdict('vehicle_trap', False, dn, norm, f'deny:{dn}')

    # 3. Vehicle / non-mission prop traps (only allowed when active quest asks to drive/ride)
    vt = _match_any(norm, VEHICLE_TRAP_TERMS)
    # Also reject compound noun phrases like "hard drive" or "flash drive" from vehicle trap 'drive'
    if vt == 'drive' and re.search(r'\b(hard|flash|usb|thumb|data|shard|disk|test)\s+drive\b', norm):
        vt = None
    if vt is not None:
        if vt == 'distract' and 'distract' in normalize_prompt(quest_text):
            return PromptVerdict('mission_interact', True, vt, norm, 'quest_distract')
        if vt in ('ride', 'get in', 'drive', 'steal', 'enter vehicle') and quest_wants_vehicle(quest_text):
            return PromptVerdict('mission_interact', True, vt, norm, f'quest_vehicle:{vt}')
        return PromptVerdict('vehicle_trap', False, vt, norm, f'vehicle_or_prop_trap:{vt}')
    m_toggle = re.search(r'\bturn\s+(?:on|off)\b', norm)
    if m_toggle is not None:
        tail = norm[m_toggle.end():]
        qnorm = normalize_prompt(quest_text)
        if (re.search(r'^\s*[^a-z0-9]*r[^a-z0-9]+[a-z]{4,}', tail)
                and not any(k in qnorm for k in ('turn on', 'turn off', 'distract'))):
            return PromptVerdict('vehicle_trap', False, 'distract_prop', norm, 'ambient_distract_toggle')
    if re.search(r'(?<![0-9a-z])take\s+contro[l1!|i]?(?![0-9a-z])', norm):
        if 'take control' not in normalize_prompt(quest_text):
            return PromptVerdict('vehicle_trap', False, 'take control', norm, 'ambient_take_control')

    # 4. Dialogue progression prompts
    dl = _match_any(norm, DIALOGUE_TERMS)
    if dl is not None:
        return PromptVerdict('dialogue_choice', True, dl, norm, f'dialogue:{dl}')

    # 5. General mission / world interaction verbs + card extra_allow
    ea = _match_any(norm, extra_allow)
    if ea is not None:
        return PromptVerdict('mission_interact', True, ea, norm, f'card_allow:{ea}')
    it = _match_any(norm, INTERACT_TERMS)
    if it is not None:
        return PromptVerdict('mission_interact', True, it, norm, f'interact:{it}')
    for alias, canonical in INTERACT_OCR_ALIASES:
        if _match_any(norm, (alias,)) is not None:
            return PromptVerdict('mission_interact', True, canonical, norm, f'interact_ocr:{canonical}')

    return PromptVerdict('unknown', False, '', norm, 'unrecognized')


def roi_red_locked(crop_rgb: Any, *, min_ratio: float = 0.045) -> bool:
    """Detect strong red-tinted locked/unmet-requirement icon or label inside a prompt ROI crop."""
    if crop_rgb is None:
        return False
    arr = np.asarray(crop_rgb)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.size == 0:
        return False
    z = arr[..., :3].astype(np.int16)
    red_px = (z[..., 0] >= 185) & ((z[..., 0] - z[..., 1]) >= 95) & ((z[..., 0] - z[..., 2]) >= 85)
    # Only flag when NOT dominated by cyan/yellow interactive text
    cyan_px = (z[..., 1] >= 150) & (z[..., 2] >= 165) & (z[..., 0] <= 120)
    r_frac = float(np.mean(red_px))
    c_frac = float(np.mean(cyan_px))
    return r_frac >= min_ratio and r_frac > c_frac * 2.0


def _angle_diff(a: float, b: float) -> float:
    return abs(((float(a) - float(b)) + 180.0) % 360.0 - 180.0)


@dataclass
class _LockedEntry:
    yaw_deg: float
    expires_ns: int
    label: str
    cls_vec: Optional[np.ndarray] = None


class LockedPromptMemory:
    """Short-to-medium-term blacklist of locked/unpowered doors or futile prompts.

    Matches by yaw sector (``<= yaw_tol_deg``) AND, when DINOv2 CLS vectors are available,
    cosine similarity (``>= min_sim``) so moving to a different room never hides a new door
    pointing at the same compass angle.
    """

    def __init__(
        self,
        *,
        ttl_ms: float = 120_000.0,
        yaw_tol_deg: float = 28.0,
        min_sim: float = 0.84,
        max_entries: int = 32,
    ) -> None:
        self.ttl_ms = float(ttl_ms)
        self.yaw_tol_deg = float(yaw_tol_deg)
        self.min_sim = float(min_sim)
        self.max_entries = max(4, int(max_entries))
        self._entries: list[_LockedEntry] = []

    def _prune(self, now_ns: int) -> None:
        self._entries = [e for e in self._entries if e.expires_ns > now_ns]

    def mark_locked(
        self,
        yaw_deg: float,
        now_ns: int,
        *,
        label: str = '',
        cls_vec: Optional[np.ndarray] = None,
        ttl_ms: Optional[float] = None,
    ) -> bool:
        """Record a locked prompt; returns True only when newly added (prevents 10 Hz log spam)."""
        self._prune(now_ns)
        dur = self.ttl_ms if ttl_ms is None else float(ttl_ms)
        exp = int(now_ns) + int(max(1_000.0, dur) * 1e6)
        vec = None
        if cls_vec is not None:
            v = np.asarray(cls_vec, dtype=np.float32).reshape(-1)
            n = float(np.linalg.norm(v))
            if n > 1e-8 and math.isfinite(n):
                vec = (v / n).astype(np.float32, copy=False)
        for e in self._entries:
            if _angle_diff(e.yaw_deg, yaw_deg) <= self.yaw_tol_deg * 0.7:
                if vec is None or e.cls_vec is None or float(np.dot(vec, e.cls_vec)) >= self.min_sim:
                    e.expires_ns = max(e.expires_ns, exp)
                    if label:
                        e.label = label
                    return False
        self._entries.append(_LockedEntry(float(yaw_deg) % 360.0, exp, label[:40], vec))
        if len(self._entries) > self.max_entries:
            self._entries.pop(0)
        return True

    def is_locked(
        self,
        yaw_deg: float,
        now_ns: int,
        *,
        cls_vec: Optional[np.ndarray] = None,
    ) -> bool:
        self._prune(now_ns)
        vec = None
        if cls_vec is not None:
            v = np.asarray(cls_vec, dtype=np.float32).reshape(-1)
            n = float(np.linalg.norm(v))
            if n > 1e-8 and math.isfinite(n):
                vec = v / n
        for e in self._entries:
            if _angle_diff(e.yaw_deg, yaw_deg) > self.yaw_tol_deg:
                continue
            if vec is not None and e.cls_vec is not None and vec.shape == e.cls_vec.shape:
                if float(np.dot(vec, e.cls_vec)) < self.min_sim:
                    continue
            return True
        return False

    def clear(self) -> None:
        self._entries.clear()

    def count(self, now_ns: int) -> int:
        self._prune(now_ns)
        return len(self._entries)
