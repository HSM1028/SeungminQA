from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image,ImageDraw,ImageFont
import zipfile

root=Path(__file__).parent
src=Path('C:/Users/hasun/OneDrive/바탕 화면/202213180_하승민_발표자료_아키텍처추가.pptx')
out=src.with_name('202213180_하승민_발표자료_아키텍처_기술방법추가.pptx')
p=Presentation(src)
before=[s._element.xml for s in p.slides]
s=p.slides.add_slide(p.slide_layouts[6])
s.background.fill.solid();s.background.fill.fore_color.rgb=RGBColor(255,255,255)
im=Image.new('RGB',(2000,1125),'white');d=ImageDraw.Draw(im)
scale=150
def text(x,y,w,h,value,size=17,bold=False):
    sh=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
    tf=sh.text_frame;tf.margin_left=0;tf.margin_right=0;tf.margin_top=0;tf.margin_bottom=0
    for i,line in enumerate(value.split('\n')):
        q=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        q.text=line;q.font.name='맑은 고딕';q.font.size=Pt(size);q.font.bold=bold;q.font.color.rgb=RGBColor(0,0,0)
        f=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf' if bold else 'C:/Windows/Fonts/malgun.ttf',round(size*scale/72))
        d.text((round(x*scale),round((y+i*size/72*1.25)*scale)),line,font=f,fill='black')
def rect(x,y,w,h):
    sh=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid();sh.fill.fore_color.rgb=RGBColor(255,255,255);sh.line.color.rgb=RGBColor(0,0,0);sh.line.width=Pt(.7)
    d.rectangle((x*scale,y*scale,(x+w)*scale,(y+h)*scale),outline='black',width=2)

text(.65,.65,12,.6,'03  핵심 기술 | 인식·조작·녹화·분석 방법',29,True)
text(.65,1.38,12,.4,'설계·기술 검토 기준임 · 일부 기술 실험 코드가 있으며, 아래 전체 흐름의 제품 통합은 예정임',14)
text(.85,1.98,2,.35,'구분',15,True)
text(3.05,1.98,4,.35,'사용 방법',15,True)
text(7.50,1.98,5,.35,'QA에서의 역할',15,True)
rows=[
 ('로컬 LLM','로컬 추론 서비스 · 모델 선정 예정','핵심 프레임·로그·성능 증거로\n원인 후보와 보고서 생성'),
 ('이미지 인식','프레임 차이·템플릿 매칭·OCR\nOpenCV 기반 처리 검토','저비용 인식 우선 적용\n불확실한 화면만 시각 모델로 보조'),
 ('게임 조작','Route·Skill → Win32 SendInput','키보드·마우스 입력 수행\n대상·포커스 확인, 손실 시 키 해제'),
 ('동영상 녹화','Windows Graphics Capture → FFmpeg','순환 버퍼로 사고 전후 구간 보존\n영상 시각과 입력·지표 동기화'),
 ('동영상 분석','핵심 프레임 추출·변화량·OCR\n로그·성능 지표와 시간선 비교','정지·검은 화면 등 이상 후보 구간화\n필요한 구간만 모델 분석에 전달'),
]
for i,(a,b,c) in enumerate(rows):
    y=2.43+i*.76
    rect(.65,y,12.03,.70)
    text(.85,y+.15,2.05,.5,a,18,True)
    text(3.05,y+.09,4.3,.6,b,15)
    text(7.50,y+.09,4.95,.6,c,15)
text(.65,6.56,12,.40,'화면 관측 → 상태 판단 → 경로 실행 → 녹화·계측 → 이상 구간 분석 → 보고서',18,True)
text(.65,7.02,12,.3,'LLM은 매 프레임 조작하거나 버그를 확정하지 않음 · 모델이 중단돼도 기본 실행·기록을 유지하는 설계임',12)
ids=p.slides._sldIdLst;entry=ids[-1];ids.remove(entry);ids.insert(4,entry)
p.save(out)
q=Presentation(out)
assert len(q.slides)==8
assert [s._element.xml for i,s in enumerate(q.slides) if i!=4]==before
with zipfile.ZipFile(out) as z:assert z.testzip() is None
im.save(root/'인식_조작_녹화_분석_방법.png')
(root/'기술방법_근거.txt').write_text('기획서 v3.0: 8.21, 10, 12, 기술 스택 표; Plan/01_TARGET_ARCHITECTURE.md; spike/W00-C/r1/Program.cs 및 perception/perception.py.\n현재 기술·설계 검토와 전체 제품 통합을 구분함. 모델명은 확정하지 않음.\n발표 권장: 약 25~30초. 화면 인식과 경로로 조작하고, 녹화 및 성능 지표를 함께 분석하며, 로컬 LLM은 필요한 증거만 받아 원인 후보와 보고서를 작성하는 역할임.',encoding='utf-8')
print(out)
print('PASS: 8 slides; prior 7 slide XMLs unchanged; ZIP integrity valid')
