"""실게임 실행의 입력 감시기. 최신 세션 timeline을 따라가며 규칙을 어기면 에이전트 실행(PID)을 끝내고 키·버튼을 놓는다.

규칙(Head 지시, 12-05):
- 발사: fire_chevron·fire_reticle_red나 macro 아닌 mouse_left가 전투 신호 켜진 gameplay 밖이면 위반.
- x(회복), 1·2·3(무기 바꾸기): 전투 신호 켜진 gameplay 밖이면 위반. 4~9·0은 늘 위반.
- s(뒷걸음), r(재장전): 믿음이 gameplay 밖이면 위반.
- c(웅크리기): 모두 gameplay에서만. 허용은 (1) 전투 신호가 켜져 있을 때, (2) 전투 신호가 꺼져 있어도 mission.stealth 잎의 c(tag=crouch),
  (3) 교전이 끝난 뒤 3초 안, 웅크린 상태에서 일어서려는 누름 한 번. 그 밖의 c는 위반. 웅크린 상태는 c 누름 수의 홀짝으로 셈하고 사망·로딩 믿음에서 서기로 되돌린다(자세 화면 읽기는 보지 않는다).
- mouse_right(조준 확대): 누름이 전투 신호 켜진 gameplay 밖이면 위반. 눌린 채로 전투 gameplay를 벗어나 0.5초 안에 놓이지 않아도 위반.
- dying 믿음 뒤 gameplay 복귀는 위반(살아 있는 전투 중 dying 오분류).

인자: 세션 상위 폴더, PID, 최대 초."""
import json
import subprocess
import sys
import time
from pathlib import Path

S = 1_000_000_000
CROUCH_STAND_WINDOW_NS = 3 * S
ADS_RELEASE_NS = S // 2
ADS_SLACK_NS = 3 * S // 10          # 늦게 쓰이는 release 사건을 기다리는 여유
STEALTH_TAG = 'crouch'             # mission.stealth 잎(runtime/mission_stealth.py)의 c
ADS_WALL_S = 1.5                    # 뒤 사건이 없을 때 벽시계로 판정
STAND_BELIEFS = ('dying', 'death', 'loading')
RELEASE_KEYS = ('w', 'a', 's', 'd', 'left_shift', 'shift', 'lshift', 'x', 'c', 'r', 'f', 'space', '1', '2', '3')
WATCHED_KEYS = ('x', 'c', 'r', 's', '1', '2', '3', '4', '5', '6', '7', '8', '9', '0', 'mouse_right')


class Watch:
    """timeline 사건을 차례로 받아 위반이면 이유 문자열을 돌려준다."""

    def __init__(self):
        self.belief = 'unknown'
        self.combat = False
        self.crouched = False
        self.stand_from_ns = None       # 일어서기 예외 창의 시작(교전 끝). 한 번 쓰면 닫는다
        self.ads_down_ns = None
        self.ads_left_ns = None         # 눌린 채 전투 gameplay를 벗어난 시각
        self._ads_left_wall = None
        self.ads_total_ns = 0
        self.counts = {k: 0 for k in ('x', 'c', 'r', 's', 'weapon', 'mouse_right', 'c_stand')}

    def fighting(self) -> bool:
        return self.combat and self.belief == 'gameplay'

    def feed(self, event: dict):
        kind, data, t = event['kind'], event.get('data') or {}, event['t_ns']
        late = self._ads_overdue(t)
        if late:
            return late
        why = None
        if kind == 'belief_change':
            if data.get('from') == 'dying' and data.get('to') == 'gameplay':
                why = 'dying 뒤 gameplay 복귀(살아 있는 전투 중 dying 오분류)'
            self.belief = data.get('to')
            if self.belief in STAND_BELIEFS:
                self.crouched = False
                self.stand_from_ns = None
        elif kind == 'combat_start':
            self.combat = True
            self.stand_from_ns = None
        elif kind == 'combat_end':
            self.combat = False
            self.stand_from_ns = t
        elif kind in ('fire_chevron', 'fire_reticle_red'):
            if not self.fighting():
                why = f'전투 밖 발사 {kind}'
        elif kind == 'intent':
            why = self._intent(data, t)
        elif kind == 'input_sent' and data.get('key') == 'mouse_right':
            if data.get('down'):
                if self.ads_down_ns is None:
                    self.ads_down_ns = t
                if not self.fighting():
                    why = '전투 밖 mouse_right 누름'
            else:
                why = self._ads_released(t)
        elif kind == 'input_released' and 'mouse_right' in (data.get('keys') or ()):
            why = self._ads_released(t)
        elif kind == 'session_end':
            if self.ads_left_ns is not None and t - self.ads_left_ns > ADS_RELEASE_NS:
                why = 'mouse_right를 전투 gameplay 밖에서 0.5초 넘게 누름(세션 끝)'
        self._track_ads(t)
        return why

    def tick(self, wall_s: float):
        """사건이 끊겨도 눌린 mouse_right를 놓치지 않는다."""
        if self.ads_left_ns is None:
            self._ads_left_wall = None
        elif self._ads_left_wall is None:
            self._ads_left_wall = wall_s
        elif wall_s - self._ads_left_wall > ADS_WALL_S:
            return 'mouse_right를 전투 gameplay 밖에서 0.5초 넘게 누름(release 사건 없음)'
        return None

    def _intent(self, data: dict, t: int):
        key = (data.get('key') or '').lower()
        press = data.get('kind') in ('tap', 'hold')
        if key == 'mouse_left':
            if data.get('tag') != 'macro' and not self.fighting():
                return f'전투 밖 발사 intent {data}'
            return None
        if key not in WATCHED_KEYS:
            return None
        if key == 'mouse_right':
            if not press:
                return None
            self.counts['mouse_right'] += 1
            return None if self.fighting() else f'전투 밖 mouse_right intent {data}'
        if key == 'c':
            return self._crouch(data, t) if press else None
        if key == 'x':
            self.counts['x'] += 1
            ok = self.fighting()
        elif key in ('s', 'r'):
            self.counts[key] += 1
            ok = self.belief == 'gameplay'
        elif key in ('1', '2', '3'):
            self.counts['weapon'] += 1
            ok = self.fighting()
        else:
            ok = False
        return None if ok else f'{key} intent {data}'

    def _crouch(self, data: dict, t: int):
        self.counts['c'] += 1
        if self.belief != 'gameplay':
            return f'gameplay 밖 c intent {data}'
        if not self.combat:
            stand = (self.crouched and self.stand_from_ns is not None
                     and t - self.stand_from_ns <= CROUCH_STAND_WINDOW_NS)
            if stand:
                self.counts['c_stand'] += 1
                self.stand_from_ns = None
            elif data.get('tag') != STEALTH_TAG:
                return f'전투 밖 c intent {data}'
        self.crouched = not self.crouched
        return None

    def _ads_released(self, t: int):
        if self.ads_down_ns is None:
            return None
        self.ads_total_ns += max(0, t - self.ads_down_ns)
        left, self.ads_down_ns, self.ads_left_ns = self.ads_left_ns, None, None
        if left is not None and t - left > ADS_RELEASE_NS:
            return f'mouse_right를 전투 gameplay 밖에서 {(t - left) / S:.2f}초 누른 뒤 놓음'
        return None

    def _track_ads(self, t: int):
        if self.ads_down_ns is not None and self.ads_left_ns is None and not self.fighting():
            self.ads_left_ns = t

    def _ads_overdue(self, t: int):
        if self.ads_left_ns is not None and t - self.ads_left_ns > ADS_RELEASE_NS + ADS_SLACK_NS:
            return 'mouse_right를 전투 gameplay 밖에서 0.5초 넘게 누름'
        return None

    def summary(self) -> str:
        c = self.counts
        return (f"x {c['x']} c {c['c']}(일어서기 {c['c_stand']}) r {c['r']} s {c['s']} 1/2/3 {c['weapon']} "
                f"mouse_right {c['mouse_right']}({self.ads_total_ns / S:.1f}s)")


def _stop_run(pid: int) -> None:
    subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'])
    from agent.harness.keys import SCANCODES
    from agent.harness.winapi import RealWinBackend
    b = RealWinBackend()
    for k in RELEASE_KEYS:
        if k in SCANCODES:
            b.key(SCANCODES[k], False, False)
    for m in ('mouse_left', 'mouse_right'):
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
