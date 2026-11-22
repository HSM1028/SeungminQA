"""녹화된 실행에서 '자기 입력만으로 위치 추정'이 얼마나 맞는지 본다. 인자: 실행 폴더 접두(예: roam5).

입력: timeline.jsonl의 intent(이동 키 hold/release, 시점 이동 dx)와 observation(화면 변화).
정답: truth.jsonl의 pose(위치, yaw).
"""
import bisect
import io
import json
import math
import sys

run = sys.argv[1]
UNITS_PER_DEG = 10.0
ev = [json.loads(l) for l in io.open(run + '/timeline.jsonl', encoding='utf-8')]
tr = [json.loads(l) for l in io.open(run + '-truth.jsonl', encoding='utf-8')]
poses = [t for t in tr if t['type'] == 'pose']
pt = [p['qpc'] * 100 for p in poses]

# 정답에서 걷는 속도(전진 키만 누르고 실제로 움직일 때)
speeds = []
for a, b in zip(poses, poses[1:]):
    dt = (b['qpc'] - a['qpc']) * 100 / 1e9
    d = math.hypot(b['pos'][0] - a['pos'][0], b['pos'][2] - a['pos'][2])
    if dt > 0:
        speeds.append(d / dt)
speeds.sort()
SPEED = speeds[int(len(speeds) * 0.9)]
print('walk speed (p90 of truth)', round(SPEED, 2), 'm/s')

KEYS = {'w': (0, 1), 's': (0, -1), 'a': (-1, 0), 'd': (1, 0)}
held = {}
yaw = poses[0]['yaw']
x, z = poses[0]['pos'][0], poses[0]['pos'][2]
obs = [(e['t_ns'], e['data']['signals'].get('motion', 1.0)) for e in ev if e['kind'] == 'observation']
ot = [o[0] for o in obs]


def moving_at(t):
    i = bisect.bisect_right(ot, t) - 1
    return obs[i][1] >= 0.01 if i >= 0 else True


def integrate(use_motion):
    held = {}
    yaw = poses[0]['yaw']
    x, z = poses[0]['pos'][0], poses[0]['pos'][2]
    last = None
    track = []
    stream = [e for e in ev if e['kind'] == 'intent' and e['t_ns'] >= pt[0]]
    STEP = 50_000_000
    t = pt[0]
    i = 0
    end = pt[-1]
    while t < end:
        while i < len(stream) and stream[i]['t_ns'] <= t:
            d = stream[i]['data']
            k = d.get('key')
            if d['kind'] == 'hold' and k in KEYS:
                held[k] = stream[i]['t_ns'] + 600_000_000      # 임대가 끊기면 500 ms 뒤 풀린다
            elif d['kind'] == 'tap' and k in KEYS:
                held[k] = stream[i]['t_ns'] + int((d.get('ms') or 80) * 1e6)
            elif d['kind'] == 'release' and k in KEYS:
                held.pop(k, None)
            elif d['kind'] == 'release_all':
                held.clear()
            elif d['kind'] == 'move':
                yaw += (d.get('dx') or 0) / UNITS_PER_DEG
            i += 1
        fx = fz = 0.0
        for k, (sx, sz) in KEYS.items():
            if k in held:
                fx += sx
                fz += sz
        if (fx or fz) and (not use_motion or moving_at(t)):
            n = math.hypot(fx, fz)
            r = math.radians(yaw)
            dt = STEP / 1e9
            x += (fz / n * math.sin(r) + fx / n * math.cos(r)) * SPEED * dt
            z += (fz / n * math.cos(r) - fx / n * math.sin(r)) * SPEED * dt
        track.append((t, x, z, yaw))
        t += STEP
    return track


def report(name, track):
    errs = []
    yaw_errs = []
    for mark in (30, 60, 120, 300, 600, 890):
        t = pt[0] + mark * 1e9
        if t > pt[-1]:
            continue
        j = min(range(len(track)), key=lambda k: abs(track[k][0] - t))
        p = poses[bisect.bisect_left(pt, t)]
        e = math.hypot(track[j][1] - p['pos'][0], track[j][2] - p['pos'][2])
        ye = (track[j][3] - p['yaw'] + 180) % 360 - 180
        errs.append((mark, round(e, 1)))
        yaw_errs.append((mark, round(ye, 1)))
    print(name, 'position error (s, m):', errs)
    print(name, 'yaw error (s, deg):', yaw_errs)


report('inputs only        ', integrate(False))
report('inputs + still-screen', integrate(True))
# 짧은 구간 오차: 10초 구간마다 다시 정답에서 시작했을 때의 끝점 오차(국소 정확도)
