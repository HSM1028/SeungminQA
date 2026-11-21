"""키 이름 -> 스캔코드 표. 입력은 스캔코드로만 보낸다(가상키 코드는 쓰지 않는다)."""
from __future__ import annotations

from typing import Optional

from agent.contracts import MOUSE_KEYS

_LETTERS = {
    'q': 0x10, 'w': 0x11, 'e': 0x12, 'r': 0x13, 't': 0x14, 'y': 0x15, 'u': 0x16, 'i': 0x17,
    'o': 0x18, 'p': 0x19, 'a': 0x1e, 's': 0x1f, 'd': 0x20, 'f': 0x21, 'g': 0x22, 'h': 0x23,
    'j': 0x24, 'k': 0x25, 'l': 0x26, 'z': 0x2c, 'x': 0x2d, 'c': 0x2e, 'v': 0x2f, 'b': 0x30,
    'n': 0x31, 'm': 0x32,
}
_DIGITS = {str(n): 0x02 + n - 1 for n in range(1, 10)}
_DIGITS['0'] = 0x0b
_FUNCTION = {f'f{n}': 0x3a + n for n in range(1, 11)}
_FUNCTION.update({'f11': 0x57, 'f12': 0x58})
_OTHER = {
    'space': 0x39, 'ctrl': 0x1d, 'shift': 0x2a, 'alt': 0x38, 'escape': 0x01, 'tab': 0x0f,
    'enter': 0x1c, 'backspace': 0x0e,
}
_ARROWS = {'up': 0x48, 'down': 0x50, 'left': 0x4b, 'right': 0x4d}

SCANCODES: dict[str, int] = {**_LETTERS, **_DIGITS, **_FUNCTION, **_OTHER, **_ARROWS}
EXTENDED = frozenset(_ARROWS)
"""방향키는 확장 키 플래그(KEYEVENTF_EXTENDEDKEY)를 붙여 보낸다."""

RESERVED = frozenset({'f8', 'f9', 'alt'})
"""표에는 있으나 입력 코어가 보내지 않는 키.

f8·f9는 비상 정지와 개입 표시 단축키다. alt는 Alt+Tab, Alt+F4, Alt+Space처럼 게임 창 밖으로
나가거나 창을 닫는 조합의 재료라서 막는다. 게임이 alt를 꼭 써야 하면 그때 조합별로 연다.
"""


def is_known(key: object) -> bool:
    """키 이름이 표에 있거나 마우스 버튼이면 True. 대소문자를 구분한다."""
    return isinstance(key, str) and (key in SCANCODES or key in MOUSE_KEYS)


def scancode(key: str) -> Optional[tuple[int, bool]]:
    """(스캔코드, 확장 여부). 키보드 키가 아니면 None."""
    code = SCANCODES.get(key)
    return None if code is None else (code, key in EXTENDED)
