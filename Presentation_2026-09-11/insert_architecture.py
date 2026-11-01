from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
import zipfile

ROOT = Path(__file__).parent
SOURCE = Path('C:/Users/hasun/OneDrive/바탕 화면/202213180_하승민_발표자료.pptx')
OUTPUT = SOURCE.with_name(SOURCE.stem + '_아키텍처추가.pptx')
img = Image.new('RGB', (2400, 1060), 'white')
d = ImageDraw.Draw(img)
font = 'C:/Windows/Fonts/malgun.ttf'
bold = 'C:/Windows/Fonts/malgunbd.ttf'
def txt(x,y,s,size=30,b=False):
    d.text((x,y),s,font=ImageFont.truetype(bold if b else font,size),fill='black')
def center(box,s,y,size=32,b=False):
    f=ImageFont.truetype(bold if b else font,size)
    w=d.textlength(s,font=f)
    d.text(((box[0]+box[2]-w)/2,y),s,font=f,fill='black')
def dash(a,b,width=3):
    import math
    dx,dy=b[0]-a[0],b[1]-a[1]
    length=math.hypot(dx,dy)
    for i in range(0,int(length),18):
        j=min(i+10,length)
        d.line((a[0]+dx*i/length,a[1]+dy*i/length,a[0]+dx*j/length,a[1]+dy*j/length),fill='black',width=width)
def arrow(x1,y1,x2,y2):
    dash((x1,y1),(x2,y2))
    d.polygon([(x2,y2),(x2-16,y2-9),(x2-16,y2+9)],fill='black')
def box(r,dashed=False):
    if dashed:
        x1,y1,x2,y2=r
        for a,b in [((x1,y1),(x2,y1)),((x2,y1),(x2,y2)),((x2,y2),(x1,y2)),((x1,y2),(x1,y1))]:dash(a,b)
    else:d.rounded_rectangle(r,radius=12,outline='black',width=4)

txt(35,15,'모듈 구조',38,True)
txt(345,24,'프로젝트 골격 구성됨 · 점선은 구현·연결 예정 범위임',29)
xs=[35,645,1255,1865]
labels=[('Studio','사용자 설정·실행 요청'),('Orchestrator','캠페인·상태·작업 배정'),('Worker','Route·Agent로 경로 수행'),('Windows 어댑터','게임 실행·입력·캡처·계측')]
for i,(x,(name,detail)) in enumerate(zip(xs,labels)):
    r=(x,100,x+500,280);box(r,True)
    center(r,name,133,39,True);center(r,detail,210,29)
    if i<3:arrow(x+513,187,x+596,187)
    dash((x+250,285),(x+250,360))
box((35,360,2365,520))
txt(70,385,'구현됨  |  Contracts · 공통 데이터 계약',36,True)
txt(70,453,'실행 계획 · 입력 임대 · 성능 상태 · 보고서 개정  /  JSON 직렬화 · 계약 검증 코드',31)
txt(35,565,'검증 기반',31,True)
txt(255,565,'계약 단위·통합 시험 / 아키텍처 의존성 시험 / Harness 코드 작성됨',29)
d.line((35,642,2365,642),fill='black',width=2)
txt(35,680,'주력 개발 흐름  |  프로파일링 완전 자동화',38,True)
lower=[('Metrics','게임·QA 부하를 구분해 수집'),('Baselines','구간별 집계·기준선 비교'),('Incidents / Evidence','이상 구간·재현 증거 연결'),('Reporting','성능·재현 보고서 자동 생성')]
for i,(x,(name,detail)) in enumerate(zip(xs,lower)):
    r=(x,765,x+500,945);box(r,True)
    center(r,name,800,35,True);center(r,detail,878,27)
    if i<3:arrow(x+513,853,x+596,853)
txt(35,990,'현재는 기반 구현 단계임 · 실제 게임 실행부터 자동 보고서까지의 통합은 아직 완료되지 않음',29)
png=ROOT/'QA_자동화_아키텍처.png';img.save(png)

p=Presentation(SOURCE)
original_xml=[s._element.xml for s in p.slides]
s=p.slides.add_slide(p.slide_layouts[6])
s.background.fill.solid();s.background.fill.fore_color.rgb=RGBColor(255,255,255)
t=s.shapes.add_textbox(Inches(.65),Inches(.65),Inches(12),Inches(.65)).text_frame
para=t.paragraphs[0];para.text='03  핵심 기술 | QA 자동화 아키텍처'
para.font.name='맑은 고딕';para.font.size=Pt(29);para.font.bold=True;para.font.color.rgb=RGBColor(0,0,0)
s.shapes.add_picture(str(png),Inches(.65),Inches(1.65),width=Inches(12.03))
notes='현재 작성된 것은 공통 계약과 검증 코드, 모듈별 프로젝트 골격입니다. 설정과 실행 관리, 실제 게임 제어의 책임을 나눴으며, 이를 기반으로 계측부터 비교와 보고서 생성까지 연결할 예정입니다.\n근거: src/SentinelQA.Contracts/ContractModels.cs, ContractJson.cs, ContractValidation.cs; .codex/Plan/01_TARGET_ARCHITECTURE.md; .codex/Plan/05_WAVE_STATUS.md.\n도식의 점선은 실행 완료가 아니라 구현 및 연결 예정 범위임. 발표 권장 약 25초.'
(ROOT/'아키텍처_발표메모.txt').write_text(notes,encoding='utf-8')
ids=p.slides._sldIdLst
new=ids[-1];ids.remove(new);ids.insert(3,new)
p.save(OUTPUT)
q=Presentation(OUTPUT)
assert len(q.slides)==7
assert [s._element.xml for i,s in enumerate(q.slides) if i!=3]==original_xml,'Existing slides changed'
assert len(q.slides[3].shapes)==2
with zipfile.ZipFile(OUTPUT) as z:assert z.testzip() is None
print(OUTPUT)
print(png)
print('PASS: 7 slides; existing 6 slide XMLs unchanged; diagram image inserted; ZIP valid')
