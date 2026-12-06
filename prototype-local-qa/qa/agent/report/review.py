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
import secrets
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
    """roots 아래의 incidents/<이름>/incident.json을 모두 읽는다. 같은 사건(게임·세션 이름·종류·t0)은 한 번만:
    복사해 둔 세션 폴더나 다시 만든 _2 묶음이 모집단을 부풀리지 않게 한다."""
    found: dict[tuple, dict] = {}
    for root in roots:
        for path in sorted(Path(root).glob('**/incidents/*/incident.json')):
            folder = path.parent.resolve()
            data = _load_json(path)
            if not isinstance(data.get('kind'), str) or not isinstance(data.get('t0_ns'), int):
                continue
            session = folder.parent.parent
            game = str(_load_json(session / 'summary.json').get('game') or session.parent.name)
            found.setdefault((game, session.name, data['kind'], data['t0_ns']),
                             {'folder': folder, 'session': session, 'game': game, 'data': data})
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
    out, seen = [], {}
    for label, base, offset in FRAME_POINTS:
        want = (t0 if base == 't0' else t1) + int(offset * 1e9)
        t, path = min(frames, key=lambda f: abs(f[0] - want))
        near = abs(t - want) <= 1e9          # 기록 창이 짧아 그 시점 프레임이 없으면 그렇다고 적는다(브라우저 확인에서 발견)
        text = (f'{label} ({(t - t0) / 1e9:+.1f}초)' if near
                else f'{label}: 그 시점 프레임 없음, 가장 가까운 것 ({(t - t0) / 1e9:+.1f}초)')
        if path in seen:
            if near and not seen[path][1]:   # 같은 프레임을 정확히 맞는 시점이 쓰면 그 시점 라벨이 이긴다
                seen[path][0]['label'] = text
                seen[path][1] = True
            continue
        src = _thumb(path)
        if src is not None:
            item = {'label': text, 'src': src}
            seen[path] = [item, near]
            out.append(item)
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


def strata(items: Sequence[dict]) -> dict[str, int]:
    """'게임/종류'별 건수."""
    out: dict[str, int] = {}
    for item in items:
        key = f'{item["game"]}/{item["data"]["kind"]}'
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def render(entries: Sequence[dict], title: str, meta: Optional[dict] = None) -> str:
    """meta: 표본을 해석할 정보(build, population, sampled, count, per_session, seed). 결과 파일에 그대로 담긴다."""
    doc = {'title': title, 'meta': {'build': secrets.token_hex(6), 'population': {}, **(meta or {})},
           'items': list(entries)}
    blob = json.dumps(doc, ensure_ascii=False).replace('<', '\\u003c')
    return PAGE.replace('__DATA__', blob)


def build(roots: Sequence[Path], out: Path, count: int = 40, per_session: int = 6, seed: int = 0,
          title: str = '사건 검토 (C3)') -> tuple[Path, list[dict]]:
    found = find_incidents(roots)
    picked = sample(found, count, per_session, seed)
    meta = {'population': strata(found), 'sampled': strata(picked), 'count': count, 'per_session': per_session,
            'seed': seed}
    entries = [entry(i) for i in picked]
    out.mkdir(parents=True, exist_ok=True)
    page = out / 'review.html'
    page.write_text(render(entries, title, meta), encoding='utf-8', newline='\n')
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
봇이 헤매거나 전투에서 죽어서 난 것은 게임 결함이 아니니 '오탐'을 누르고 메모에 '봇'이라고 적습니다(게임 자체의 크래시·끊김은 정탐).
검토 시간은 사건이 화면에 있는 동안 자동으로 잽니다(다른 탭에 가면 멈춤). 단축키 1·2·3, 이동은 ← →.
자리를 비우거나 다른 창을 볼 때는 꼭 '일시정지'를 누릅니다. 끝나면 '결과 파일 저장'을 누릅니다.</p>
<p id="saved"></p>
<button id="start">검토 시작</button><button id="reset" hidden>저장된 결과 지우고 처음부터</button></div>
<p id="locked" hidden><b>이 페이지가 다른 탭에서도 열렸습니다. 이 탭은 멈췄습니다. 새 탭에서 계속하거나 이 탭을 새로고침하세요.</b></p>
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
const KEY='c3-review:'+D.meta.build;
let R={}, cur=0, since=null, paused=false, running=false, dirty=false, locked=false;
try{R=JSON.parse(localStorage.getItem(KEY))||{}}catch(e){}
const rec=id=>R[id]||(R[id]={verdict:null,seconds:0,memo:''});
function stop(){if(since!==null){rec(D.items[cur].id).seconds+=(performance.now()-since)/1000;since=null}}
const finished=()=>D.items.every(i=>R[i.id]&&R[i.id].verdict);
function go(){if(running&&!paused&&!locked&&!document.hidden&&!finished()&&since===null)since=performance.now()}
function keep(){if(locked)return;try{localStorage.setItem(KEY,JSON.stringify(R))}catch(e){}}
function result(){
 const items=D.items.map(i=>{const r=R[i.id]||{verdict:null,seconds:0,memo:''};
  return {id:i.id,game:i.game,kind:i.kind,severity:i.severity,probe:i.probe,verdict:r.verdict,seconds:Math.round(r.seconds*10)/10,memo:r.memo}});
 const done=items.filter(x=>x.verdict), tp=done.filter(x=>x.verdict==='tp').length, fp=done.filter(x=>x.verdict==='fp').length;
 const secs=done.reduce((a,x)=>a+x.seconds,0);
 // 표본은 종류를 돌아가며 뽑아 드문 종류가 많다. 종류별 정탐률을 모집단 건수로 가중한 값을 함께 낸다
 const by={};let w=0,wp=0;
 for(const x of items){const k=x.game+'/'+x.kind,s=by[k]||(by[k]={population:D.meta.population[k]||0,sampled:0,reviewed:0,true_positive:0,false_positive:0});
  s.sampled++;if(x.verdict)s.reviewed++;if(x.verdict==='tp')s.true_positive++;if(x.verdict==='fp')s.false_positive++}
 for(const s of Object.values(by)){const n=s.true_positive+s.false_positive;s.precision=n?s.true_positive/n:null;
  if(n&&s.population){w+=s.population;wp+=s.population*s.precision}}
 return {title:D.title,meta:D.meta,by_kind:by,weighted_precision:w?wp/w:null,weighted_population:w,
  all_seconds:items.reduce((a,x)=>a+x.seconds,0),saved:new Date().toISOString(),total:items.length,reviewed:done.length,true_positive:tp,false_positive:fp,
  unsure:done.length-tp-fp,precision:tp+fp?tp/(tp+fp):null,minutes_per_incident:done.length?secs/done.length/60:null,
  review_minutes:secs/60,items}}
const pct=v=>v===null?'-':(100*v).toFixed(0)+'%';
function summary(){const r=result();$('sum').textContent=`검토 ${r.reviewed}/${r.total} · 정탐 ${r.true_positive} 오탐 ${r.false_positive} 불가 ${r.unsure}`+
 ` · 정탐률 ${pct(r.precision)}(모집단 가중 ${pct(r.weighted_precision)}) · 건당 ${r.minutes_per_incident===null?'-':r.minutes_per_incident.toFixed(2)+'분'}`}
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
function judge(v){if(paused||locked)return;stop();rec(D.items[cur].id).verdict=v;dirty=true;
 if(cur<D.items.length-1)show(cur+1);else{mark();keep();summary()}}   // 마지막 판정 뒤에는 시간을 더 재지 않는다
$('title').textContent=D.title;
function intro(){const n=D.items.filter(i=>R[i.id]&&R[i.id].verdict).length;
 $('saved').textContent=n?`이 브라우저에 저장된 판정 ${n}건이 있습니다. 이어서 검토합니다.`:'';$('reset').hidden=!n}
intro();
$('reset').onclick=()=>{if(!confirm('저장된 판정과 시간을 지웁니다.'))return;R={};keep();intro()};
$('start').onclick=()=>{if(!D.items.length)return;$('intro').hidden=true;$('main').hidden=false;running=true;
 const k=D.items.findIndex(i=>!(R[i.id]&&R[i.id].verdict));show(k<0?0:k)};
document.querySelectorAll('[data-v]').forEach(b=>b.onclick=()=>{if(b.blur)b.blur();judge(b.dataset.v)});
$('prev').onclick=()=>show(cur-1);$('next').onclick=()=>show(cur+1);
$('pause').onclick=()=>{paused=!paused;$('pause').textContent=paused?'다시 시작':'일시정지';if(paused){stop();keep()}else go()};
$('memo').oninput=()=>{rec(D.items[cur].id).memo=$('memo').value;dirty=true;keep()};
$('save').onclick=()=>{stop();keep();const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify(result(),null,1)],{type:'application/json'}));
 a.download='review_result.json';a.click();dirty=false;summary();go()};
// 이어하기: 파일의 판정 있는 항목만 합친다. 이 브라우저에 이미 있는 판정은 두고, 시간은 큰 값을 쓴다
function merge(doc){const ids=new Set(D.items.map(i=>i.id));
 const rows=doc.items.filter(x=>ids.has(x.id)&&x.verdict&&typeof x.seconds==='number');
 for(const x of rows){const r=rec(x.id);if(!r.verdict)r.verdict=x.verdict;r.seconds=Math.max(r.seconds,x.seconds);if(!r.memo)r.memo=x.memo||''}
 return rows.length}
$('load').onchange=async e=>{const f=e.target.files[0];if(!f)return;stop();
 try{const n=merge(JSON.parse(await f.text()));alert(`${n}건을 합쳤습니다`)}catch(err){alert('읽지 못함(아무것도 바꾸지 않음): '+err)}
 e.target.value='';keep();show(cur)};
document.addEventListener('visibilitychange',()=>{if(document.hidden){stop();keep()}else go()});
window.addEventListener('storage',e=>{if(e.key!==KEY)return;stop();locked=true;$('main').hidden=true;$('intro').hidden=true;$('locked').hidden=false});
setInterval(()=>{if(since!==null){stop();keep();go()}},5000);      // 브라우저가 죽어도 몇 초만 잃는다
document.addEventListener('keydown',e=>{if(!running||e.target===$('memo')||e.repeat||e.ctrlKey||e.altKey||e.metaKey)return;
 if(e.key==='1')judge('tp');else if(e.key==='2')judge('fp');else if(e.key==='3')judge('unsure');
 else if(e.key==='ArrowLeft')show(cur-1);else if(e.key==='ArrowRight')show(cur+1)});
window.addEventListener('beforeunload',e=>{stop();keep();if(dirty&&!locked)e.preventDefault()});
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
