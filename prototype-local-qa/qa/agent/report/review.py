"""사람 검토 비용(C3) 페이지. 여러 세션의 R0 사건 표본을 프레임과 함께 로컬 HTML 한 장에 모은다.

사람은 사건마다 정탐·오탐·판단 불가를 고르고, 사건별 검토 시간은 페이지가 잰다(탭이 보일 때만).
결과는 브라우저 저장소에 자동 보관하고 '결과 파일 저장'으로 review_result.json을 받는다. 외부로 보내는 것은 없다.

    ..\\.venv\\Scripts\\python -m agent.report.review <세션 폴더 또는 그 상위 폴더> [...] --out <폴더> [--count 40]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import random
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Sequence

from PIL import Image

KST = timezone(timedelta(hours=9))
THUMB_WIDTH = 480
INPUT_ROWS = 30
FRAME_POINTS = (('발생 2초 전', 't0', -2.0), ('발생 시점', 't0', 0.0), ('끝', 't1', 0.5))


def _load_json(path: Path) -> dict:
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _session_start(session: Path) -> tuple[Optional[int], Optional[datetime]]:
    """timeline.jsonl 첫 줄의 (t_ns, 시작 시각). 없으면 (None, None)."""
    try:
        with open(session / 'timeline.jsonl', encoding='utf-8') as f:
            first = json.loads(f.readline())
        t = int(first['t_ns'])
    except (OSError, ValueError, KeyError, TypeError):
        return None, None
    try:
        started = datetime.fromisoformat((first.get('data') or {})['started_utc']).astimezone(KST)
    except (KeyError, ValueError, TypeError):
        started = None
    return t, started


def find_incidents(roots: Sequence[Path]) -> list[dict]:
    """roots 아래의 incidents/<이름>/incident.json을 모두 읽는다. 같은 폴더는 한 번만."""
    found: dict[Path, dict] = {}
    for root in roots:
        for path in sorted(Path(root).glob('**/incidents/*/incident.json')):
            folder = path.parent.resolve()
            data = _load_json(path)
            if folder in found or not isinstance(data.get('kind'), str) or not isinstance(data.get('t0_ns'), int):
                continue
            session = folder.parent.parent
            game = _load_json(session / 'summary.json').get('game') or session.parent.name
            found[folder] = {'folder': folder, 'session': session, 'game': str(game), 'data': data}
    return list(found.values())


def sample(items: Sequence[dict], count: int, per_session: int = 6, seed: int = 0) -> list[dict]:
    """(게임, 사건 종류)를 돌아가며 한 건씩 뽑는다. 드문 종류는 다 들어가고 흔한 종류가 남은 자리를 채운다.
    한 세션에서는 per_session건까지. 고른 것은 게임·세션·시각 순으로 돌려준다."""
    rng = random.Random(seed)
    groups: dict[tuple, list] = {}
    for item in sorted(items, key=lambda i: str(i['folder'])):
        groups.setdefault((item['game'], item['data']['kind']), []).append(item)
    for group in groups.values():
        rng.shuffle(group)
    order = sorted(groups, key=lambda k: (len(groups[k]), k))      # 드문 종류부터
    used: dict[Path, int] = {}
    picked: list = []
    while len(picked) < count and any(groups[k] for k in order):
        for key in order:
            while groups[key]:
                item = groups[key].pop()
                if used.get(item['session'], 0) < per_session:
                    used[item['session']] = used.get(item['session'], 0) + 1
                    picked.append(item)
                    break
            if len(picked) >= count:
                break
    return sorted(picked, key=lambda i: (i['game'], str(i['session']), i['data']['t0_ns']))


def _frames(folder: Path, data: dict) -> list[tuple[int, Path]]:
    out = []
    for path in (folder / 'frames').glob('*.jpg'):
        m = re.match(r'(\d+)_', path.name)
        if m:
            out.append((int(m.group(1)), path))
    return sorted(out)


def _thumb(path: Path) -> Optional[str]:
    try:
        with Image.open(path) as image:
            image = image.convert('RGB')
            if image.width > THUMB_WIDTH:
                image = image.resize((THUMB_WIDTH, round(image.height * THUMB_WIDTH / image.width)))
            buf = io.BytesIO()
            image.save(buf, 'JPEG', quality=72)
    except OSError:
        return None
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def pick_frames(folder: Path, data: dict) -> list[dict]:
    frames = _frames(folder, data)
    if not frames:
        return []
    t0 = data['t0_ns']
    t1 = data.get('t1_ns') if isinstance(data.get('t1_ns'), int) else t0
    out, seen = [], set()
    for label, base, offset in FRAME_POINTS:
        want = (t0 if base == 't0' else t1) + int(offset * 1e9)
        t, path = min(frames, key=lambda f: abs(f[0] - want))
        if path in seen:
            continue
        seen.add(path)
        src = _thumb(path)
        if src is not None:
            out.append({'label': f'{label} ({(t - t0) / 1e9:+.1f}초)', 'src': src})
    return out


def repro_inputs(folder: Path) -> list[str]:
    """repro.md의 입력 순서 표에서 발생 시점에 가까운 INPUT_ROWS줄(`발생 기준 초 · 종류 · 내용`)."""
    try:
        text = (folder / 'repro.md').read_text(encoding='utf-8')
    except OSError:
        return []
    rows = []
    for line in text.split('## 입력 순서', 1)[-1].splitlines():
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if len(cells) == 4:
            try:
                rows.append((float(cells[1]), f'{cells[1]}초 · {cells[2]} · {cells[3]}'))
            except ValueError:
                continue
    near = sorted(sorted(range(len(rows)), key=lambda i: abs(rows[i][0]))[:INPUT_ROWS])
    return [rows[i][1] for i in near]


def entry(item: dict) -> dict:
    data, folder, session = item['data'], item['folder'], item['session']
    start_ns, started = _session_start(session)
    t0 = data['t0_ns']
    when = ''
    if start_ns is not None:
        offset = max(0.0, (t0 - start_ns) / 1e9)
        when = f'세션 시작 후 {int(offset // 60)}분 {offset % 60:04.1f}초'
        if started is not None:
            when += f' ({(started + timedelta(seconds=offset)):%m-%d %H:%M:%S} KST)'
    t1 = data.get('t1_ns')
    return {'id': f'{item["game"]}/{session.name}/{folder.name}', 'game': item['game'], 'kind': data['kind'],
            'severity': str(data.get('severity', '?')), 'when': when,
            'seconds': round((t1 - t0) / 1e9, 1) if isinstance(t1, int) else None,
            'probe': bool(data.get('during_probe')),
            'detail': json.dumps(data.get('detail'), ensure_ascii=False, indent=1),
            'frames': pick_frames(folder, data), 'inputs': repro_inputs(folder), 'folder': str(folder)}


def render(entries: Sequence[dict], title: str) -> str:
    blob = json.dumps({'title': title, 'items': list(entries)}, ensure_ascii=False).replace('<', '\\u003c')
    return PAGE.replace('__DATA__', blob)


def build(roots: Sequence[Path], out: Path, count: int = 40, per_session: int = 6, seed: int = 0,
          title: str = '사건 검토 (C3)') -> tuple[Path, list[dict]]:
    picked = sample(find_incidents(roots), count, per_session, seed)
    entries = [entry(i) for i in picked]
    out.mkdir(parents=True, exist_ok=True)
    page = out / 'review.html'
    page.write_text(render(entries, title), encoding='utf-8', newline='\n')
    return page, entries


PAGE = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>QA 사건 검토</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1500px;padding:16px;background:#fff;color:#111}
button{font:inherit;padding:8px 16px;margin:4px 4px 4px 0;cursor:pointer}
button.on{background:#14532d;color:#fff}
.frames{display:flex;flex-wrap:wrap;gap:8px}
figure{margin:0;flex:1 1 320px}figure img{width:100%;border:1px solid #999}
pre{background:#f3f4f6;padding:8px;overflow:auto;max-height:260px}
#bar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;border-bottom:1px solid #ccc;padding-bottom:8px}
input[type=text]{font:inherit;width:100%;box-sizing:border-box;padding:6px}
</style></head><body>
<h2 id="title"></h2>
<div id="intro">
<p>사건마다 프레임과 입력을 보고 <b>정탐</b>(QA가 봐야 할 진짜 문제), <b>오탐</b>, <b>판단 불가</b> 중 하나를 고릅니다.
검토 시간은 사건이 화면에 있는 동안 자동으로 잽니다(다른 탭에 가면 멈춤). 단축키 1·2·3, 이동은 ← →.
쉬려면 '일시정지'를 누릅니다. 끝나면 '결과 파일 저장'을 누릅니다.</p>
<button id="start">검토 시작</button></div>
<div id="main" hidden>
<div id="bar"><span id="pos"></span><span id="sum"></span><button id="pause">일시정지</button>
<button id="save">결과 파일 저장</button><label>이어하기(결과 파일) <input type="file" id="load" accept=".json"></label></div>
<h3 id="head"></h3><div id="meta"></div>
<div class="frames" id="frames"></div>
<div><button data-v="tp">1 정탐</button><button data-v="fp">2 오탐</button><button data-v="unsure">3 판단 불가</button>
<button id="prev">← 이전</button><button id="next">다음 →</button></div>
<input type="text" id="memo" placeholder="메모(선택)">
<details><summary>상세</summary><pre id="detail"></pre></details>
<details open><summary>재현 입력(발생 시점 기준)</summary><pre id="inputs"></pre></details>
<p id="folder"></p></div>
<script type="application/json" id="data">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent), $=id=>document.getElementById(id);
const KEY='c3-review:'+D.items.map(i=>i.id).join('|').length+':'+(D.items[0]||{}).id+':'+D.items.length;
let R={}, cur=0, since=null, paused=false, running=false, dirty=false;
try{R=JSON.parse(localStorage.getItem(KEY))||{}}catch(e){}
const rec=id=>R[id]||(R[id]={verdict:null,seconds:0,memo:''});
function stop(){if(since!==null){rec(D.items[cur].id).seconds+=(performance.now()-since)/1000;since=null}}
function go(){if(running&&!paused&&!document.hidden&&since===null)since=performance.now()}
function keep(){try{localStorage.setItem(KEY,JSON.stringify(R))}catch(e){}}
function result(){
 const items=D.items.map(i=>{const r=R[i.id]||{verdict:null,seconds:0,memo:''};
  return {id:i.id,game:i.game,kind:i.kind,severity:i.severity,verdict:r.verdict,seconds:Math.round(r.seconds*10)/10,memo:r.memo}});
 const done=items.filter(x=>x.verdict), tp=done.filter(x=>x.verdict==='tp').length, fp=done.filter(x=>x.verdict==='fp').length;
 const secs=done.reduce((a,x)=>a+x.seconds,0);
 return {title:D.title,saved:new Date().toISOString(),total:items.length,reviewed:done.length,true_positive:tp,false_positive:fp,
  unsure:done.length-tp-fp,precision:tp+fp?tp/(tp+fp):null,minutes_per_incident:done.length?secs/done.length/60:null,
  review_minutes:secs/60,items}}
function summary(){const r=result();$('sum').textContent=`검토 ${r.reviewed}/${r.total} · 정탐 ${r.true_positive} 오탐 ${r.false_positive} 불가 ${r.unsure}`+
 ` · 정탐률 ${r.precision===null?'-':(100*r.precision).toFixed(0)+'%'} · 건당 ${r.minutes_per_incident===null?'-':r.minutes_per_incident.toFixed(2)+'분'}`}
function mark(){const v=rec(D.items[cur].id).verdict;
 document.querySelectorAll('[data-v]').forEach(b=>b.classList.toggle('on',b.dataset.v===v))}
function show(n){
 stop();cur=Math.max(0,Math.min(D.items.length-1,n));const i=D.items[cur], r=rec(i.id);
 $('pos').textContent=`${cur+1} / ${D.items.length}`;
 $('head').textContent=`${i.game} · ${i.kind} · 심각도 ${i.severity}`;
 $('meta').textContent=`${i.when}${i.seconds===null?'':' · 지속 '+i.seconds+'초'}${i.probe?' · 탐침 중':''}`;
 $('frames').replaceChildren(...i.frames.map(f=>{const g=document.createElement('figure'),m=document.createElement('img'),c=document.createElement('figcaption');
  m.src=f.src;m.alt=f.label;c.textContent=f.label;m.onclick=()=>g.style.flexBasis=g.style.flexBasis?'':'100%';g.append(m,c);return g}));
 $('detail').textContent=i.detail;$('inputs').textContent=i.inputs.join('\\n')||'(입력 기록 없음)';
 $('folder').textContent='증거 폴더: '+i.folder;$('memo').value=r.memo;
 mark();keep();summary();go()}
function judge(v){if(paused)return;stop();rec(D.items[cur].id).verdict=v;dirty=true;
 if(cur<D.items.length-1)show(cur+1);else{mark();keep();summary()}}   // 마지막 판정 뒤에는 시간을 더 재지 않는다
$('title').textContent=D.title;
$('start').onclick=()=>{if(!D.items.length)return;$('intro').hidden=true;$('main').hidden=false;running=true;
 const k=D.items.findIndex(i=>!(R[i.id]&&R[i.id].verdict));show(k<0?0:k)};
document.querySelectorAll('[data-v]').forEach(b=>b.onclick=()=>judge(b.dataset.v));
$('prev').onclick=()=>show(cur-1);$('next').onclick=()=>show(cur+1);
$('pause').onclick=()=>{paused=!paused;$('pause').textContent=paused?'다시 시작':'일시정지';if(paused){stop();keep()}else go()};
$('memo').oninput=()=>{rec(D.items[cur].id).memo=$('memo').value;dirty=true;keep()};
$('save').onclick=()=>{stop();keep();const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify(result(),null,1)],{type:'application/json'}));
 a.download='review_result.json';a.click();dirty=false;summary();go()};
$('load').onchange=async e=>{const f=e.target.files[0];if(!f)return;stop();
 try{for(const x of JSON.parse(await f.text()).items)R[x.id]={verdict:x.verdict,seconds:x.seconds,memo:x.memo||''}}catch(err){alert('읽지 못함: '+err)}
 since=null;keep();show(cur)};
document.addEventListener('visibilitychange',()=>{if(document.hidden){stop();keep()}else go()});
document.addEventListener('keydown',e=>{if(!running||e.target===$('memo'))return;
 if(e.key==='1')judge('tp');else if(e.key==='2')judge('fp');else if(e.key==='3')judge('unsure');
 else if(e.key==='ArrowLeft')show(cur-1);else if(e.key==='ArrowRight')show(cur+1)});
window.addEventListener('beforeunload',e=>{stop();keep();if(dirty)e.preventDefault()});
</script></body></html>
"""


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog='agent.report.review', description='R0 사건 표본의 사람 검토 페이지를 만든다')
    parser.add_argument('roots', nargs='+', help='세션 폴더 또는 그 상위 폴더')
    parser.add_argument('--out', required=True, help='review.html을 둘 폴더')
    parser.add_argument('--count', type=int, default=40)
    parser.add_argument('--per-session', type=int, default=6)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--title', default='사건 검토 (C3)')
    args = parser.parse_args(argv)
    page, entries = build([Path(r) for r in args.roots], Path(args.out), args.count, args.per_session, args.seed,
                          args.title)
    kinds: dict[str, int] = {}
    for e in entries:
        kinds[f'{e["game"]}/{e["kind"]}'] = kinds.get(f'{e["game"]}/{e["kind"]}', 0) + 1
    print(f'{page}: {len(entries)}건 {kinds}, 프레임 없는 사건 {sum(not e["frames"] for e in entries)}')
    return 0 if entries else 1


if __name__ == '__main__':
    raise SystemExit(main())
