"""아레나가 OS 입력(SendInput)을 받는지 확인한다. 자동 주행 없이 띄우고 W 2초 + 마우스 오른쪽 300단위를 보낸 뒤
정답 로그에서 이동 거리와 시점 변화를 잰다. 실행 중 아레나 창이 잠깐 포커스를 가져간다.

실행: qa 폴더에서 `python -m agent.eval.arena_input_check --exe <Arena.exe> --out <폴더>`
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'qwen-player'))
import windows_actor  # noqa: E402

from agent.eval import oracle_arena  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--exe', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    exe, out = Path(a.exe).resolve(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    truth = out / 'input-check.jsonl'
    proc = subprocess.Popen([str(exe), '-seed', '3', '-truth', str(truth), '-logFile', str(out / 'input-check.log'),
                             '-window', '960x540', '-quit-after', '20'])
    backend = windows_actor.Windows()
    binding = None
    for _ in range(100):
        found = backend.windows(windows_actor.exact_exe(str(exe)))
        if found: binding = found[0]; break
        time.sleep(0.2)
    if binding is None:
        proc.kill(); print('FAIL 창을 찾지 못함'); return 1
    time.sleep(3)  # 맵 생성·첫 프레임
    # 사용자가 다른 창을 쓰고 있으면 Windows가 포커스 전환을 막는다. 몇 번만 다시 시도하고 안 되면 실패로 끝낸다.
    for attempt in range(5):
        try: backend.focus(binding); break
        except windows_actor.SafetyError as ex:
            if attempt == 4:
                proc.kill(); print(f'FAIL 포커스를 가져오지 못함 ({ex}). 아레나 창을 한 번 클릭한 뒤 다시 실행하세요.'); return 1
            time.sleep(1.0)
    backend.key('w', True); time.sleep(2.0); backend.key('w', False)
    time.sleep(0.3)
    for _ in range(10): backend.move(30, 0); time.sleep(0.03)
    time.sleep(0.5)
    proc.wait(timeout=40)
    header, poses, events = oracle_arena.load(truth)
    start = next(q for q in poses if q['t'] >= 1.0)
    end = poses[-1]
    moved = math.hypot(end['pos'][0] - start['pos'][0], end['pos'][2] - start['pos'][2])
    turned = (end['yaw'] - start['yaw'] + 540) % 360 - 180
    result = {'moved_m': round(moved, 2), 'turned_deg': round(turned, 1), 'expected_turn_deg': 30.0,
              'pass': moved > 3.0 and abs(turned - 30.0) < 6.0}
    (out / 'input-check.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(('PASS ' if result['pass'] else 'FAIL ') + json.dumps(result, ensure_ascii=False))
    return 0 if result['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
