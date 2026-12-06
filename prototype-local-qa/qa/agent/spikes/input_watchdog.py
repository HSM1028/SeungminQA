"""실게임 실행의 입력 감시기. 최신 세션 timeline을 따라가며 규칙을 어기면 에이전트 실행(PID)을 끝내고 키·버튼을 놓는다.

규칙(Head 지시, 12-05). gameplay는 카드에서 class가 gameplay인 믿음(gameplay, holocall)이다: 에이전트 판정과 같게 본다.
- 발사: fire_chevron·fire_reticle_red나 macro 아닌 mouse_left 누름이 전투 신호 켜진 gameplay 밖이면 위반.
- mouse_left 누르고 있기(macro 제외): 한 번에 500 ms를 넘거나, 누른 채 전투 gameplay를 벗어나 0.3초 안에 놓이지 않으면 위반.
- x(회복), 1·2·3(무기 바꾸기, 탄약 조건 없음): 전투 신호 켜진 gameplay 밖이면 위반. 같은 1·2·3 키를 2초 안에 3번 넘게 누르면 위반.
- 스킬 키(SKILL_COOLDOWN_NS): mouse_middle(전투 장비 던지기), ctrl(회피·대시), q(특수 동작·빠른 근접). 누름이 전투 신호 켜진 gameplay 밖이면 위반.
  같은 키를 앞서 누른 시각에서 각각 30·3·20초 안에 다시 누르면 위반.
- ALLOWED_KEYS에 없는 키(4~9·0, enter 등)는 늘 위반.
- s(뒷걸음), r(재장전): 믿음이 gameplay 밖이면 위반.
- c(웅크리기): 모두 gameplay에서만. 허용은 (1) 전투 신호가 켜져 있을 때, (2) 전투 신호가 꺼져 있어도 mission.stealth 잎의 c(tag=crouch),
  (3) 교전이 끝난 뒤 3초 안, 웅크린 상태에서 일어서려는 누름 한 번. 그 밖의 c는 위반. 웅크린 상태는 받아들여진 c 누름 수의 홀짝으로 셈하고 사망·로딩 믿음에서 서기로 되돌린다(자세 화면 읽기는 보지 않는다). 거절된 c(input_rejected, 전경 없음 등)는 홀짝·횟수에서 빼고, 일어서기 예외를 썼으면 그 창을 되돌린다.
- mouse_right(조준 확대): 누름이 전투 신호 켜진 gameplay 밖이면 위반. 눌린 채로 전투 gameplay를 벗어나 0.5초 안에 놓이지 않아도 위반.
- dying 믿음 뒤 gameplay 복귀는 위반(살아 있는 전투 중 dying 오분류).
- 세이브 불러오기 사전 단계(태그 load_save): timeline의 load_save_step(action=begin)부터 load_save_end까지가 창이다. 창 안에서만, 태그 load_save인 의도 중
  kind가 point·move인 것과 kind tap의 키 mouse_left·escape·down을 한도 안에서 허용한다. hold·release·release_all 등 그 밖 kind, 그 밖 키, 창 밖의 태그 load_save 의도, 한도 초과는 위반.
  한도는 통로(GuardedActuator)와 근원을 나눠 감시기가 따로 읽는다: mouse_left는 늘 2회, down은 감시기가 카드(games/<game>/gamecard.json의 save_load.max_down)에서 직접 읽은 값
  (game은 timeline의 session_start 사건 data.game, 없으면 cyberpunk2077. 읽기 실패·키 없음·정수 아님·음수면 0이라 down 전부 위반. begin 사건 detail.max_down은 무시한다),
  escape는 begin 사건 detail.verify_only가 True일 때만 1회(아니면 0. session_start에는 실행 옵션이 없어 이쪽은 begin 사건 값을 쓴다).
  end 없이 끝난 창은 끝까지 열려 있다. begin 없는 end는 무시한다. 이미 열린 창의 begin은 한도를 다시 세지 않는다(한도도 처음 begin의 것). 열렸다 닫힌 창 뒤에 begin이 다시 오면 위반이다(세션당 1회).
  창이 한 번도 없으면 위 규칙만 적용된다.

인자: 세션 상위 폴더, PID, 최대 초."""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

S = 1_000_000_000
GAMEPLAY_BELIEFS = ('gameplay', 'holocall')
ALLOWED_KEYS = ('w', 'a', 's', 'd', 'f', 'space', 'shift', 'escape', 'x', 'c', 'r', '1', '2', '3', 'mouse_left', 'mouse_right',
                'mouse_middle', 'ctrl', 'q')
SKILL_COOLDOWN_NS = {'mouse_middle': 30 * S, 'ctrl': 3 * S, 'q': 20 * S}
WEAPON_WINDOW_NS = 2 * S
WEAPON_MAX_PRESSES = 3
CROUCH_STAND_WINDOW_NS = 3 * S
HOLD_SLACK_NS = 3 * S // 10         # 늦게 쓰이는 release 사건을 기다리는 여유
STEALTH_TAG = 'crouch'             # mission.stealth 잎(runtime/mission_stealth.py)의 c
HOLD_WALL_S = 1.5                   # 뒤 사건이 없을 때 벽시계로 판정
REJECT_EARLY_NS = S                 # intent보다 먼저 버스에 오른 c 거절을 그 intent에 붙이는 한도
STAND_BELIEFS = ('dying', 'death', 'loading')
LOAD_SAVE_TAG = 'load_save'         # 세이브 불러오기 사전 단계(runtime/load_save.py)의 의도 태그
LOAD_SAVE_KEYS = ('mouse_left', 'escape', 'down')               # 창 안에서 tap을 허용하는 키. down 한도는 카드, escape는 begin 사건 verify_only에서 정한다
LOAD_SAVE_MOUSE_LEFT_MAX = 2
DEFAULT_GAME = 'cyberpunk2077'      # session_start 사건이 없을 때 읽는 카드
QA_DIR = Path(__file__).resolve().parents[2]
GAME_NAME_RE = re.compile(r'[A-Za-z0-9_-]+')
RELEASE_KEYS = ('w', 'a', 's', 'd', 'left_shift', 'shift', 'lshift', 'x', 'c', 'r', 'f', 'space', '1', '2', '3', 'ctrl', 'q')


def card_max_down(game) -> int:
    """games/<game>/gamecard.json의 save_load.max_down. 통로(GuardedActuator)가 쓰는 값과 같은 파일을 감시기가 따로 읽는다.
    게임 이름이 틀렸거나 읽기 실패·키 없음·정수 아님(bool 포함)·음수면 0(down 전부 위반)."""
    try:
        if not isinstance(game, str) or not GAME_NAME_RE.fullmatch(game):
            return 0
        card = json.loads((QA_DIR / 'games' / game / 'gamecard.json').read_text(encoding='utf-8'))
        value = card['save_load']['max_down']
    except Exception:
        return 0
    return value if type(value) is int and value >= 0 else 0


class Hold:
    """누르고 있는 버튼 하나. 누른 길이(max_ns)와 전투 gameplay를 벗어난 뒤 놓기까지(leave_ns)를 본다."""

    def __init__(self, name: str, leave_ns: int, max_ns=None):
        self.name, self.leave_ns, self.max_ns = name, leave_ns, max_ns
        self.total_ns = self.longest_ns = 0
        self.clear()

    def clear(self):
        self.down_ns = self.down_proc = self.left_ns = self._wall = None

    def down(self, t: int, proc):
        if self.down_ns is None:
            self.down_ns, self.down_proc = t, proc

    def track(self, t: int, fighting: bool):
        if self.down_ns is not None and self.left_ns is None and not fighting:
            self.left_ns = t
            self._wall = None

    def release(self, t: int, proc):
        if self.down_ns is None:
            return None
        both = proc is not None and self.down_proc is not None
        length = max(0, proc - self.down_proc if both else t - self.down_ns)
        left = self.left_ns
        self.total_ns += length
        self.longest_ns = max(self.longest_ns, length)
        self.clear()
        if left is not None and t - left > self.leave_ns:
            return f'{self.name}를 전투 gameplay 밖에서 {(t - left) / S:.2f}초 누른 뒤 놓음'
        if self.max_ns is not None and length > self.max_ns:
            return f'{self.name}를 {length / S:.2f}초 누름(한도 {self.max_ns / S}초)'
        return None

    def overdue(self, t: int):
        if self.left_ns is not None and t - self.left_ns > self.leave_ns + HOLD_SLACK_NS:
            return f'{self.name}를 전투 gameplay 밖에서 {self.leave_ns / S}초 넘게 누름'
        if self.max_ns is not None and self.down_ns is not None and t - self.down_ns > self.max_ns + HOLD_SLACK_NS:
            return f'{self.name}를 {self.max_ns / S}초 넘게 누름'
        return None

    def tick(self, wall_s: float):
        if self.down_ns is None or (self.left_ns is None and self.max_ns is None):
            self._wall = None
        elif self._wall is None:
            self._wall = wall_s
        elif wall_s - self._wall > HOLD_WALL_S:
            return f'{self.name} 누름이 안 놓임(release 사건 없음)'
        return None


class Watch:
    """timeline 사건을 차례로 받아 위반이면 이유 문자열을 돌려준다."""

    def __init__(self, max_down_for=card_max_down):
        self.max_down_for = max_down_for    # game -> 카드의 save_load.max_down. 시험이 바꿔 끼운다
        self.game = DEFAULT_GAME
        self.belief = 'unknown'
        self.combat = False
        self.crouched = False
        self.stand_from_ns = None       # 일어서기 예외 창의 시작(교전 끝). 한 번 쓰면 닫는다
        self.c_pending = []             # 입력 프로세스의 답을 아직 못 본 c 누름. 항목은 그 누름이 쓴 일어서기 창(안 썼으면 None)
        self.c_early_ns = None          # intent보다 먼저 온 c 거절 시각
        self.holds = {'mouse_left': Hold('mouse_left', 3 * S // 10, S // 2), 'mouse_right': Hold('mouse_right', S // 2)}
        self.weapon_presses = {k: [] for k in ('1', '2', '3')}
        self.skill_last_ns = {}
        self.load_save_open = False     # load_save_step(begin) 뒤 load_save_end 앞
        self.load_save_done = False     # 창이 한 번 열렸다 닫혔다: 세션당 1회라 다시 begin이 오면 위반
        self.load_save_counts = {k: 0 for k in LOAD_SAVE_KEYS}
        self.load_save_limits = {'mouse_left': LOAD_SAVE_MOUSE_LEFT_MAX, 'escape': 0, 'down': 0}
        self.counts ={k: 0 for k in ('x', 'c', 'r', 's', 'weapon', 'mouse_right', 'c_stand', *SKILL_COOLDOWN_NS)}

    def gameplay(self) -> bool:
        return self.belief in GAMEPLAY_BELIEFS

    def fighting(self) -> bool:
        return self.combat and self.gameplay()

    def feed(self, event: dict):
        kind, data, t = event['kind'], event.get('data') or {}, event['t_ns']
        for hold in self.holds.values():
            late = hold.overdue(t)
            if late:
                return late
        why = None
        if kind == 'belief_change':
            if data.get('from') == 'dying' and data.get('to') in GAMEPLAY_BELIEFS:
                why = 'dying 뒤 gameplay 복귀(살아 있는 전투 중 dying 오분류)'
            self.belief = data.get('to')
            if self.belief in STAND_BELIEFS:
                self.crouched = False
                self.stand_from_ns = None
                self.c_pending, self.c_early_ns = [], None
        elif kind == 'combat_start':
            self.combat = True
            self.stand_from_ns = None
        elif kind == 'combat_end':
            self.combat = False
            self.stand_from_ns = t
        elif kind in ('fire_chevron', 'fire_reticle_red'):
            if not self.fighting():
                why = f'전투 밖 발사 {kind}'
        elif kind == 'session_start':
            self.game = data.get('game')
        elif kind == 'load_save_step' and data.get('action') == 'begin':
            if self.load_save_done:
                why = 'load_save 창이 끝난 뒤 다시 begin(세션당 1회)'
            elif not self.load_save_open:
                self.load_save_open = True
                self.load_save_counts = {k: 0 for k in LOAD_SAVE_KEYS}
                self.load_save_limits = self._load_save_limits(data.get('detail'))
        elif kind == 'load_save_end':
            if self.load_save_open:
                self.load_save_done = True
            self.load_save_open = False
        elif kind == 'intent':
            why = self._intent(data, t)
        elif kind == 'input_sent' and data.get('key') in self.holds and data.get('tag') != 'macro':
            hold = self.holds[data['key']]
            if data.get('down'):
                hold.down(t, data.get('proc_ns'))
                if hold.name == 'mouse_right' and not self.fighting():
                    why = '전투 밖 mouse_right 누름'
            else:
                why = hold.release(t, data.get('proc_ns'))
        elif kind == 'input_sent' and data.get('key') == 'c':
            if data.get('down') and self.c_pending:
                self.c_pending.pop(0)
        elif kind == 'input_rejected' and data.get('key') == 'c' and data.get('kind') in ('tap', 'hold'):
            self._crouch_rejected(t)
        elif kind == 'input_released':
            for name, hold in self.holds.items():
                if name in (data.get('keys') or ()):
                    why = why or hold.release(t, data.get('proc_ns'))
        elif kind == 'session_end':
            for hold in self.holds.values():
                if hold.left_ns is not None and t - hold.left_ns > hold.leave_ns:
                    why = why or f'{hold.name}를 전투 gameplay 밖에서 누른 채 세션 끝'
        for hold in self.holds.values():
            hold.track(t, self.fighting())
        return why

    def tick(self, wall_s: float):
        """사건이 끊겨도 눌린 버튼을 놓치지 않는다."""
        for hold in self.holds.values():
            why = hold.tick(wall_s)
            if why:
                return why
        return None

    def _load_save_limits(self, detail) -> dict:
        """창의 한도. down은 카드에서 감시기가 읽은 값(begin detail.max_down은 안 본다: 읽기 실패·틀린 값이면 0), escape는 begin detail.verify_only가
        True일 때만 1(detail이 dict가 아니면 0). begin detail.max_down이 카드보다 커도 따로 위반으로 세지 않는다: 입력은 위 한도로 이미 막히고,
        begin 사건은 감시 대상 입력이 아니다."""
        detail = detail if isinstance(detail, dict) else {}
        try:
            max_down = self.max_down_for(self.game)
        except Exception:
            max_down = 0
        if type(max_down) is not int or max_down < 0:
            max_down = 0
        return {'mouse_left': LOAD_SAVE_MOUSE_LEFT_MAX, 'escape': 1 if detail.get('verify_only') is True else 0,
                'down': max_down}

    def _load_save_intent(self, data: dict):
        if not self.load_save_open:
            return f'load_save 창 밖 load_save 태그 intent {data}'
        kind, key = data.get('kind'), (data.get('key') or '').lower()
        if kind in ('point', 'move'):
            return None
        if kind != 'tap' or key not in LOAD_SAVE_KEYS:
            return f'load_save 창 안 허용 밖 intent {data}'
        self.load_save_counts[key] += 1
        if self.load_save_counts[key] > self.load_save_limits[key]:
            return f'load_save 창 안 {key}를 {self.load_save_counts[key]}번 누름(한도 {self.load_save_limits[key]})'
        return None

    def _intent(self, data: dict, t: int):
        if data.get('tag') == LOAD_SAVE_TAG:
            return self._load_save_intent(data)
        key = (data.get('key') or '').lower()
        if not key:
            return None
        if key not in ALLOWED_KEYS:
            return f'허용 목록에 없는 키 intent {data}'
        press = data.get('kind') in ('tap', 'hold')
        if key == 'mouse_left':
            if press and data.get('tag') != 'macro' and not self.fighting():
                return f'전투 밖 발사 intent {data}'
            return None
        if key == 'mouse_right':
            if not press:
                return None
            self.counts['mouse_right'] += 1
            return None if self.fighting() else f'전투 밖 mouse_right intent {data}'
        if key == 'c':
            return self._crouch(data, t) if press else None
        if key in SKILL_COOLDOWN_NS:
            return self._skill(key, data, t) if press else None
        if key == 'x':
            self.counts['x'] += 1
            ok = self.fighting()
        elif key in ('s', 'r'):
            self.counts[key] += 1
            ok = self.gameplay()
        elif key in self.weapon_presses:
            self.counts['weapon'] += 1
            ok = self.fighting()
            if press:
                recent = [p for p in self.weapon_presses[key] if t - p < WEAPON_WINDOW_NS] + [t]
                self.weapon_presses[key] = recent
                if len(recent) > WEAPON_MAX_PRESSES:
                    return f'{key}를 2초 안에 {len(recent)}번 누름'
        else:
            ok = True
        return None if ok else f'{key} intent {data}'

    def _skill(self, key: str, data: dict, t: int):
        self.counts[key] += 1
        last, self.skill_last_ns[key] = self.skill_last_ns.get(key), t
        if not self.fighting():
            return f'전투 밖 {key} intent {data}'
        if last is not None and t - last < SKILL_COOLDOWN_NS[key]:
            return f'{key}를 {(t - last) / S:.1f}초 만에 다시 누름(한도 {SKILL_COOLDOWN_NS[key] // S}초)'
        return None

    def _crouch_rejected(self, t: int):
        """받아들여지지 않은 c는 없던 것으로 한다."""
        if not self.c_pending:
            self.c_early_ns = t
            return
        used = self.c_pending.pop(0)
        self.counts['c'] -= 1
        self.crouched = not self.crouched
        if used is not None:
            self.counts['c_stand'] -= 1
            self.stand_from_ns = used

    def _crouch(self, data: dict, t: int):
        self.counts['c'] += 1
        used = None
        if not self.gameplay():
            return f'gameplay 밖 c intent {data}'
        if not self.combat:
            stand = (self.crouched and self.stand_from_ns is not None
                     and t - self.stand_from_ns <= CROUCH_STAND_WINDOW_NS)
            if stand:
                self.counts['c_stand'] += 1
                used, self.stand_from_ns = self.stand_from_ns, None
            elif data.get('tag') != STEALTH_TAG:
                return f'전투 밖 c intent {data}'
        early, self.c_early_ns = self.c_early_ns, None
        if early is not None and t - early <= REJECT_EARLY_NS:
            self.counts['c'] -= 1
            if used is not None:
                self.counts['c_stand'] -= 1
                self.stand_from_ns = used
            return None
        self.crouched = not self.crouched
        self.c_pending.append(used)
        return None

    def summary(self) -> str:
        c = self.counts
        return (f"x {c['x']} c {c['c']}(일어서기 {c['c_stand']}) r {c['r']} s {c['s']} 1/2/3 {c['weapon']} "
                f"mouse_right {c['mouse_right']}({self.holds['mouse_right'].total_ns / S:.1f}s) "
                f"mouse_left 최장 {self.holds['mouse_left'].longest_ns / S:.2f}s "
                f"mouse_middle {c['mouse_middle']} ctrl {c['ctrl']} q {c['q']}")


def _stop_run(pid: int) -> None:
    subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'])
    from agent.harness.keys import SCANCODES
    from agent.harness.winapi import RealWinBackend
    b = RealWinBackend()
    for k in RELEASE_KEYS:
        if k in SCANCODES:
            b.key(SCANCODES[k], False, False)
    for m in ('mouse_left', 'mouse_right', 'mouse_middle'):
        try:
            b.mouse_button(m, False)
        except Exception:
            pass
    print('키 놓기 보냄', flush=True)


def main(argv) -> int:
    root, pid, max_s = Path(argv[0]), int(argv[1]), float(argv[2])
    before = {p.name for p in root.iterdir()}
    t_end = time.time() + max_s
    sess = None
    while time.time() < t_end and sess is None:
        new = [p for p in root.iterdir() if p.name not in before and (p / 'timeline.jsonl').exists()]
        if new:
            sess = max(new, key=lambda p: p.name)
        else:
            time.sleep(1)
    if sess is None:
        print('세션 못 찾음')
        return 0
    print('감시', sess.name, flush=True)
    watch = Watch()
    pos, buf = 0, ''
    while time.time() < t_end:
        with open(sess / 'timeline.jsonl', encoding='utf-8') as f:
            f.seek(pos)
            buf += f.read()
            pos = f.tell()
        lines = buf.split('\n')
        buf = lines.pop()
        why, done = None, False
        for line in lines:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            why = watch.feed(event)
            done = event['kind'] == 'session_end'
            if why or done:
                break
        why = why or (None if done else watch.tick(time.monotonic()))
        if why:
            print('위반:', why, 'combat', watch.combat, 'belief', watch.belief, flush=True)
            _stop_run(pid)
            print(watch.summary())
            return 2
        if done:
            print('끝', watch.summary())
            return 0
        time.sleep(0.1)
    print('시간 끝', watch.summary())
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
