from pathlib import Path
import json, re
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement

OUT = Path(__file__).parent
PPT = OUT / 'SentinelQA_Portfolio_5min.pptx'
prs = Presentation()
prs.slide_width = Inches(13.333333)
prs.slide_height = Inches(7.5)
prs.core_properties.title = 'SentinelQA | 게임 QA 자동화 포트폴리오'
prs.core_properties.subject = '5분 발표 · 설명 3분 40초 + 영상 1분 + 전환 여유 20초'
prs.core_properties.author = 'SentinelQA'
prs.core_properties.keywords = '게임 QA, 포트폴리오, 연구 계획, Windows, Unity'
INK='182D3E'; NAVY='172E3E'; PAPER='F2F6F5'; WHITE='FFFFFF'; MUTED='607482'; LINE='DCE5E8'
GREEN='187456'; MINT='A5D9BD'; AMBER='98641C'; VIOLET='7555A5'; ROSE='AE4252'
FONT='맑은 고딕'

def rgb(c): return RGBColor.from_string(c)
def box(s,x,y,w,h,fill=WHITE,stroke=None,r=0):
    q=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if r else MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if r: q.adjustments[0]=r
    q.fill.solid(); q.fill.fore_color.rgb=rgb(fill)
    q.line.fill.background() if not stroke else None
    if stroke: q.line.color.rgb=rgb(stroke); q.line.width=Pt(.8)
    return q
def txt(s,t,x,y,w,h,size=20,color=INK,bold=False,align=PP_ALIGN.LEFT):
    q=s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf=q.text_frame; tf.clear(); tf.word_wrap=True
    tf.margin_left=tf.margin_right=0; tf.margin_top=tf.margin_bottom=0
    for i,line in enumerate(t.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph(); p.text=line
        p.alignment=align; p.font.name=FONT; p.font.size=Pt(size); p.font.bold=bold; p.font.color.rgb=rgb(color)
        p.space_before=Pt(0); p.space_after=Pt(3); p.line_spacing=1.12
        for run in p.runs:
            rp=run._r.get_or_add_rPr(); ea=OxmlElement('a:ea'); ea.set('typeface',FONT); rp.append(ea)
    return q
def pill(s,t,x,y,w,color=GREEN,bg='E3ECE6'):
    box(s,x,y,w,.33,bg,r=.15); txt(s,t,x+.1,y+.045,w-.2,.24,10,color,True)
def arrow(s,x,y,w=.42,h=.22,color=GREEN):
    q=s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h));q.fill.solid();q.fill.fore_color.rgb=rgb(color);q.line.fill.background()
def line(s,x,y,w,color=LINE,h=.015):box(s,x,y,w,h,color)
def base(n,section,title,sub='',dark=False):
    s=prs.slides.add_slide(prs.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb=rgb(NAVY if dark else PAPER)
    box(s,0,0,.15,7.5,GREEN)
    txt(s,'SENTINELQA  /  PORTFOLIO',.55,.35,5,.25,10,MINT if dark else GREEN,True)
    txt(s,section,9,.35,3.75,.28,11,'B5C7CF' if dark else MUTED,False,PP_ALIGN.RIGHT)
    if title:txt(s,title,.65,1.02,12,.62,29,WHITE if dark else INK,True)
    if sub:txt(s,sub,.67,1.79,12,.45,15,'B5C7CF' if dark else MUTED)
    line(s,.65,7.04,12,'39525E' if dark else LINE)
    txt(s,'연구·개발 계획  |  2026.09',.65,7.17,8,.19,9,'A5BAC5' if dark else MUTED)
    txt(s,f'{n:02d} / 07',11.6,7.14,1.05,.24,10,'A5BAC5' if dark else MUTED,False,PP_ALIGN.RIGHT)
    return s

scripts=[
('연구 주제',20,'0:00–0:20',
 '안녕하세요. 제가 소개할 사이드 프로젝트는 센티널 큐에이입니다. 실제 게임을 반복 플레이하고, 오류가 발생한 순간의 영상과 로그를 묶어 재현 보고서로 연결하는 도구를 목표로 합니다. 오늘은 이 프로젝트를 왜 만들고, 어떤 기술로 구현할지 소개하겠습니다.'),
('연구 배경 및 목표',35,'0:20–0:55',
 '게임 QA에서는 같은 경로를 다시 플레이하고, 문제가 생기면 조건을 맞춰 재현한 뒤, 영상과 로그를 정리하는 일이 반복됩니다. 특히 멀티플레이는 인원과 행동 순서에 따라 확인할 조합이 늘어납니다. 저는 이 반복 실행과 증거 정리를 하나의 흐름으로 묶고자 합니다. 그러면 개발자는 원인 조사에, QA 담당자는 재미와 사용자 경험을 판단하는 일에 더 집중할 수 있습니다.'),
('핵심 기술 및 연구 방법',45,'0:55–1:40',
 '핵심 구조는 실행, 관측, 분석의 분리입니다. 사용자가 테스트 경로를 정하면 실행기가 실제 키보드와 마우스 입력을 보냅니다. 화면 인식은 현재 상태를 확인하고, 영상과 로그, 성능 수치는 같은 시간선에 기록합니다. 이상이 감지되면 해당 구간을 보존하고 재현을 시도합니다. 기본 제어와 데이터 계약은 C샵과 닷넷으로 구성하며, 캡처와 녹화는 윈도 캡처와 FFmpeg를 활용할 계획입니다. 유니티 프로젝트를 연결하면 내부 상태와 소스 조사까지 확장합니다.'),
('영상',60,'1:40–2:40',
 '[영상 60초. 재생 중 추가 설명 없이 시청 시간을 확보합니다. 실제 영상은 아직 삽입되지 않았습니다. 편집자는 이 슬라이드의 중앙 영역에 영상을 삽입하고 재생 길이를 60초로 맞춥니다. 영상 내용이 정해지면 실제로 보이는 기능에 맞춰 앞뒤 연결 문장만 조정합니다.]'),
('연구 차별점',40,'2:40–3:20',
 '포트폴리오에서 강조할 설계는 세 가지입니다. 첫째, 입력을 보냈다는 사실과 게임에서 성공했다는 판정을 분리합니다. 둘째, 오류 시점의 증거와 테스트한 정확한 코드 버전을 연결합니다. AI의 분석도 정답이 아니라 근거가 있는 원인 후보로 제시합니다. 셋째, 게임별 조작과 경로는 별도 설정으로 분리합니다. 이를 통해 다른 게임에도 코어를 바꾸지 않고 연결할 수 있는 구조를 검증하려고 합니다.'),
('마일스톤',40,'3:20–4:00',
 '개발은 착수 이후 12주 시제품을 목표로 단계별로 진행합니다. 먼저 실행과 입력, 화면 상태 확인을 만들고, 다음으로 이상 탐지와 증거 보고서를 연결합니다. 후반에는 유니티 소스 조사와 재현 기능을 추가하고, 두 게임과 4인 환경에서 전체 흐름을 검증합니다. 현재는 데이터 계약과 빌드·시험 뼈대가 마련된 단계입니다. 실제 게임 입력과 캡처 환경 검증이 남아 있어, 완성된 자동 QA 제품으로 소개하는 단계는 아닙니다.'),
('최종 연구 결과물',40,'4:00–4:40',
 '최종 결과물은 윈도용 QA 실행 도구와 개발자가 검토할 수 있는 재현 보고서입니다. 보고서에는 실패 구간 영상, 재현 조건, 로그와 성능 기록을 함께 담고, 프로젝트가 연결되면 관련 코드 후보를 추가합니다. 같은 코어로 두 게임을 연결하는 것과, 실제 환경에서 재현 가능한 증거를 남기는 것을 완료 기준으로 삼겠습니다. 이 프로젝트를 통해 실행 제어부터 영상 처리와 분석까지 연결하는 도구 개발 역량을 보여주고자 합니다. 감사합니다.')
]
sources=[
 '기획서 v3.0 §§1–2; README.md',
 '기획서 v3.0 §§1.1–1.4',
 '기획서 v3.0 §§7–13,16; docs/adr/ADR-0001,0002,0004,0005,0007.md',
 '사용자 요청: 중간 영상 1분. 영상 파일 미제공.',
 '기획서 v3.0 §§7.3,11.4,13.5,16.2,16.8; Plan/01_TARGET_ARCHITECTURE.md',
 'Plan/README.md Wave 지도; Plan/05_WAVE_STATUS.md; docs/execution/W00/verdicts/W00-R2.md; src/SentinelQA.Contracts/*.cs',
 '기획서 v3.0 §§2.1,17,27; Plan/README.md W07/W11'
]

# 1 · Research subject
s=base(1,'연구 주제','',dark=True)
pill(s,'GAME QA AUTOMATION',.7,1.26,2.45,GREEN,'DCEEE3')
txt(s,'SentinelQA',.65,2.02,7.9,1.04,55,WHITE,True)
txt(s,'반복 플레이를\n재현 가능한 증거로',.7,3.23,7.5,1.5,32,WHITE,True)
txt(s,'실제 입력 · 영상 · 로그 · 성능을 연결하는 자동 QA 플랫폼',.72,5.11,11.7,.45,18,'B5C7CF')
line(s,.72,6.13,5.2,'547365',.04)
txt(s,'Windows 우선   /   Unity 선택 연동',.72,6.39,8,.33,13,MINT)
for j,(t,c) in enumerate([('PLAY','A5D9BD'),('OBSERVE','B5C7CF'),('REPRODUCE','D9C5F0')]):
    y=2.0+j*1.2;box(s,9.27,y,3.25,.88,'203E4E',r=.08);txt(s,f'0{j+1}',9.5,y+.22,.45,.3,14,c,True);txt(s,t,10.1,y+.22,2.1,.35,17,WHITE,True)
    if j<2:txt(s,'↓',10.74,y+.87,.4,.3,17,MINT)

# 2 · Background and objective
s=base(2,'연구 배경 및 목표','반복 실행과 증거 정리에서 시작한 문제', '멀티플레이에서는 인원·행동 순서·연결 상태에 따라 테스트 조합이 늘어납니다.')
cards=[('01','같은 경로 반복','빌드가 바뀔 때마다\n다시 플레이',GREEN),('02','실패 조건 재현','발생 당시의 조건과\n입력 순서 복원',AMBER),('03','증거 정리','영상·로그·성능을\n같은 시점으로 연결',VIOLET)]
for j,(n,t,b,c) in enumerate(cards):
    x=.68+j*4.19;box(s,x,2.61,3.98,2.2,WHITE,LINE,r=.05);box(s,x,2.61,3.98,.06,c)
    txt(s,n,x+.24,2.91,.6,.35,14,c,True);txt(s,t,x+.24,3.42,3.5,.42,22,INK,True);txt(s,b,x+.24,4.03,3.5,.62,16,MUTED)
box(s,.68,5.24,12.36,1.25,'E3ECE6',r=.05)
txt(s,'연구 목표',.97,5.47,1.5,.35,13,GREEN,True)
txt(s,'반복 플레이 → 재현 → 보고서까지 하나의 캠페인으로',2.65,5.54,10,.46,23,INK,True)

# 3 · Core architecture
s=base(3,'핵심 기술 및 연구 방법','실행과 관측을 분리하고, 증거로 연결합니다','목표 구조  |  화살표는 실행 순서와 관측 데이터의 전달을 나타냅니다.')
for j,(t,b,c) in enumerate([('경로 실행','Route · 실제 입력',GREEN),('상태 관측','화면 · 로그 · 성능',GREEN),('실패 재현','이상 구간 · 조건 복원',AMBER),('보고서 생성','영상 · 절차 · 근거',VIOLET)]):
    x=.68+j*3.16;box(s,x,2.65,2.87,1.4,WHITE,LINE,r=.06);txt(s,t,x+.21,2.94,2.45,.43,22,INK,True);txt(s,b,x+.21,3.53,2.5,.32,13,MUTED)
    if j<3:arrow(s,x+2.93,3.24,.18,.16,c)
box(s,.68,4.3,12.35,.77,'EAE4F2',r=.04)
txt(s,'Unity 선택 연동',.93,4.52,2.15,.34,16,VIOLET,True)
txt(s,'내부 상태 확인  +  테스트한 Commit의 코드·에셋 조사',3.45,4.52,9.2,.35,18,INK)
line(s,.71,5.43,12.29)
for j,(t,b) in enumerate([('실행 기반','C# / .NET · Route DSL'),('관측 기술','WGC · FFmpeg · OCR'),('분석 확장','Unity 계측 · Roslyn · 로컬 AI')]):
    x=.72+j*4.17;txt(s,t,x,5.7,3.9,.32,13,GREEN,True);txt(s,b,x,6.15,4.1,.38,16,INK)

# 4 · video slot; exact 16:9 rectangle, grouped for easy replacement
s=base(4,'영상','1분 영상',dark=True)
txt(s,'영상 관찰 포인트',9.9,2.27,2.62,.65,19,WHITE,True)
for j,t in enumerate(['게임 실행과 조작','오류가 발생한 순간','남겨진 증거 확인']):
    txt(s,f'0{j+1}',9.92,3.29+j*.8,.5,.32,13,MINT,True);txt(s,t,10.48,3.27+j*.8,2.22,.6,16,WHITE)
group=s.shapes.add_group_shape();group.name='VIDEO_PLACEHOLDER_REPLACE_WITH_60_SECOND_CLIP'
# group child helpers accept .shapes
g=group
box(g,.7,1.9,8.8,4.95,'203E4E','547365',r=0)
q=g.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE, Inches(4.7), Inches(3.55), Inches(.65), Inches(.66));q.rotation=90;q.fill.solid();q.fill.fore_color.rgb=rgb(MINT);q.line.fill.background()
txt(g,'영상 삽입 영역',2.66,4.53,4.85,.55,27,WHITE,True,PP_ALIGN.CENTER)
txt(g,'60초 · 16:9',3.56,5.27,3.1,.4,17,'B5C7CF',False,PP_ALIGN.CENTER)
txt(s,'영상 내용에 맞춰 우측 안내 문구를 수정할 수 있습니다.',9.92,6.07,2.73,.65,11,'B5C7CF')

# 5 · differentiators
s=base(5,'연구 차별점','검증 신뢰성과 게임 확장성을 설계합니다','개별 자동화 기능을 연결할 때 해결해야 할 세 가지 설계 과제')
rows=[('01','입력 전송 ≠ 게임 성공','화면·내부 상태로 결과를 별도 검증','정확한 성공 판정',GREEN),('02','오류 증거 ↔ 정확한 코드 버전','테스트한 Commit에서 원인 후보와 근거 추적','추적 가능한 분석',AMBER),('03','공통 Core + 게임별 설정','Profile · Route · 선택적 Adapter로 새 게임 연결','교체 가능한 구조',VIOLET)]
for j,(n,t,b,end,c) in enumerate(rows):
    y=2.55+j*1.2;box(s,.7,y,12.3,1.02,WHITE,LINE,r=.04);txt(s,n,.96,y+.29,.5,.32,15,c,True);txt(s,t,1.65,y+.18,7.5,.4,22,INK,True);txt(s,b,1.65,y+.66,8,.27,13,MUTED);pill(s,end,10.55,y+.34,2.16,c,{'187456':'E3ECE6','98641C':'FFF0D6','7555A5':'EAE4F2'}[c])
txt(s,'분석 원칙',.76,6.37,1.35,.3,12,GREEN,True);txt(s,'AI 출력은 근거·반대 근거를 포함한 가설이며, 사람이 검토합니다.',2.24,6.34,10.7,.39,17,INK)

# 6 · milestones and honest current status
s=base(6,'마일스톤','12주 시제품 계획: 실행에서 실제 게임 검증까지','착수 후 상대 일정  |  환경 확보와 단계별 검증을 전제로 한 목표입니다.')
milestones=[('1–4주','실행 기반','캠페인 · 입력 · 녹화','W01–02'),('5–8주','관측과 증거','화면 인식 · 이상 탐지\n기본 로컬 보고서','W03–04'),('9–11주','분석과 재현','Unity · 소스 조사\n재현 · 보고서 보강','W05–06'),('12주','시제품 검증','두 게임 · 4인 환경\n전체 흐름 · 장시간','W07')]
line(s,.92,2.77,11.4,GREEN,.04)
for j,(period,t,b,wave) in enumerate(milestones):
    x=.7+j*3.16;box(s,x,2.57,2.88,2.46,WHITE,LINE,r=.05);pill(s,period,x+.19,2.77,1.01);txt(s,t,x+.2,3.38,2.5,.45,22,INK,True);txt(s,b,x+.2,4.01,2.53,.69,14,MUTED);txt(s,wave,x+.2,4.72,2.49,.2,9,MUTED)
box(s,.7,5.42,12.3,1.24,'FFF0D6',r=.05)
txt(s,'현재 · 기반 준비 단계',.95,5.65,3.68,.4,20,AMBER,True)
txt(s,'데이터 계약·빌드·시험 뼈대 마련\n실제 입력·캡처 환경 검증 대기 → W00 승인 보류',4.92,5.63,7.72,.74,17,INK)

# 7 · result/portfolio
s=base(7,'최종 연구 결과물','목표 결과물: 검토하고 재현할 수 있는 QA 도구','Windows 실행 도구 + 증거 보고서 + 게임별 연결 설정')
box(s,.7,2.57,6.65,3.8,WHITE,LINE,r=.035)
txt(s,'EVIDENCE REPORT',.98,2.86,3.8,.31,13,GREEN,True);pill(s,'목표 구성 예시',5.25,2.8,1.82,AMBER,'FFF0D6')
line(s,.98,3.4,6.05)
for j,(k,v) in enumerate([('실패 구간','영상 · 스크린샷 · 시간선'),('재현 조건','빌드 · 입력 · 경로 · 초기 상태'),('관측 근거','로그 · 성능 · 게임 상태'),('선택적 분석','관련 코드 후보 · 근거 · 미검증')]):
    y=3.68+j*.61;txt(s,k,.98,y,1.3,.32,14,MUTED,True);txt(s,v,2.55,y,4.4,.36,16,INK)
txt(s,'완료를 증명할 기준',7.93,2.85,4.65,.45,23,INK,True)
for j,(a,b) in enumerate([('재현성','동일 조건에서\n실패·증거 재확인'),('범용성','같은 Core로 두 게임 연결'),('현장 검증','4인·장시간 실행으로\n전체 흐름 확인')]):
    y=3.66+j*.85;txt(s,a,7.96,y,1.3,.32,15,GREEN,True);txt(s,b,9.4,y,3.53,.58,16,INK)
txt(s,'포트폴리오 핵심 역량',.74,6.62,2.32,.27,11,GREEN,True);txt(s,'실행 제어 · 관측 데이터 통합 · 확장 가능한 아키텍처',3.1,6.59,9.7,.35,17,INK,True)

for i,s in enumerate(prs.slides):
    section,sec,timing,script=scripts[i]
    notes=f'[{i+1}/7] {section}\n권장 시간: {sec}초 | 누적: {timing}\n\n발표 원고\n{script}\n\n진행 안내\n문장마다 짧게 쉬고, 도식의 핵심 요소만 가리킵니다. 모든 슬라이드를 합쳐 설명 220초 + 영상 60초 + 전환 여유 20초 = 5분입니다. 자동 슬라이드 넘김은 설정하지 않았습니다.\n\n근거 (발표에서 읽지 않음)\n{sources[i]}\n기획서와 기술 선택은 목표 또는 W00 결정입니다. 현재 구현 상태는 2026-09-10 확인한 소스 및 2026-09-06 R2 기록 기준이며, 제품 실행 성과로 확대하지 않습니다.'
    if i==3:notes+='\n\n영상 편집 안내\n중앙 자리표시자 그룹만 제거한 후 삽입 > 비디오 > 이 장치에서 영상을 추가합니다. 위치 x=0.70인치, y=1.90인치, 크기 8.80×4.95인치. 권장 MP4 H.264/AAC, 16:9, 길이 60초. 실제 영상 내용에 따라 오른쪽 문구를 조정합니다. 영상은 현재 미삽입입니다.'
    s.notes_slide.notes_text_frame.text=notes

prs.save(PPT)
manifest=[]
for i,s in enumerate(prs.slides):
    manifest.append({'slide':i+1,'section':scripts[i][0],'seconds':scripts[i][1],'interval':scripts[i][2],'script':scripts[i][3],'source':sources[i]})
(OUT/'presentation_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
speaker='# SentinelQA · 5분 발표 원고\n\n설명 3분 40초 + 영상 1분 + 전환·호흡 여유 20초.\n시간은 리허설 목표이며 실제 발화 시간을 측정한 값은 아닙니다.\n발표자 노트에도 같은 원고가 들어 있습니다.\n\n'
for i,(t,sec,interval,script) in enumerate(scripts):speaker+=f'## {i+1}. {t} · {sec}초 ({interval})\n\n{script}\n\n'
speaker+='## 영상 삽입\n\n4번 슬라이드 중앙은 16:9 자리표시자입니다. 영상 파일은 아직 삽입하지 않았습니다. PowerPoint에서 중앙 그룹을 선택해 제거한 후, 삽입 → 비디오 → 이 장치에서 파일을 넣습니다. 위치는 왼쪽 0.70인치, 위쪽 1.90인치, 크기는 8.80 × 4.95인치입니다. 영상 길이는 60초로 맞추고 우측 문구는 실제 영상 내용에 맞춰 수정하세요.\n\n## 작성 기준\n\n첨부 이미지의 여섯 항목(연구주제, 연구 배경 및 목표, 핵심 기술 및 연구 방법, 연구 차별점, 마일스톤, 최종 연구 결과물)을 모두 반영했습니다. 기존 HTML 스킬의 남색, 밝은 본문, 녹색·황색·보라색 구분과 도식 우선 구성을 PPT로 옮겼습니다. 텍스트와 도식은 편집 가능한 PowerPoint 개체입니다.\n\n현재 제품이 완성되었다거나 성능이 개선되었다고 주장하지 않습니다. 현재 상태는 로컬 코드와 W00 R2 검토 기록에 근거하며, 마일스톤은 기존 기획의 상대 일정입니다. 12주는 W07 시제품 목표이며 최종 릴리스는 별도 검증 단계입니다.\n\n## 근거\n\n'
for i,src in enumerate(sources):speaker+=f'- 슬라이드 {i+1}: {src}\n'
speaker+='\n모든 프로젝트 근거의 루트: C:/Users/hasun/MyWorkSpace/SentinelQA/SentinelQA\n'
(OUT/'발표원고_및_영상삽입안내.md').write_text(speaker,encoding='utf-8')
print(json.dumps({'pptx':str(PPT),'slides':len(prs.slides),'seconds':sum(x[1] for x in scripts),'buffer_seconds':20,'script_characters':sum(len(x[3]) for i,x in enumerate(scripts) if i!=3)},ensure_ascii=False))
