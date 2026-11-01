from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image,ImageDraw,ImageFont
import zipfile
root=Path(__file__).parent
src=Path('C:/Users/hasun/OneDrive/바탕 화면/202213180_하승민_발표자료_아키텍처_기술방법추가.pptx')
out=src.with_name('202213180_하승민_발표자료_2주마일스톤.pptx')
p=Presentation(src)
before=[s._element.xml for s in p.slides]
matches=[i for i,s in enumerate(p.slides) if any('마일스톤' in sh.text for sh in s.shapes if sh.has_text_frame)]
assert len(matches)==1
idx=matches[0];s=p.slides[idx]
for sh in list(s.shapes):sh._element.getparent().remove(sh._element)
s.background.fill.solid();s.background.fill.fore_color.rgb=RGBColor(255,255,255)
im=Image.new('RGB',(2000,1125),'white');d=ImageDraw.Draw(im);sc=150
def text(x,y,w,h,value,size=16,b=False):
 sh=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=sh.text_frame
 tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
 for i,line in enumerate(value.split('\n')):
  q=tf.paragraphs[0] if i==0 else tf.add_paragraph();q.text=line
  q.font.name='맑은 고딕';q.font.size=Pt(size);q.font.bold=b;q.font.color.rgb=RGBColor(0,0,0)
  f=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf' if b else 'C:/Windows/Fonts/malgun.ttf',round(size*sc/72))
  d.text((x*sc,(y+i*size/72*1.25)*sc),line,font=f,fill='black')
def rect(x,y,w,h):
 sh=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
 sh.fill.solid();sh.fill.fore_color.rgb=RGBColor(255,255,255);sh.line.color.rgb=RGBColor(0,0,0);sh.line.width=Pt(.6)
 d.rectangle((x*sc,y*sc,(x+w)*sc,(y+h)*sc),outline='black',width=2)
text(.65,.6,12,.6,'05  마일스톤 | 2주 단위 개발·검증 계획',29,True)
text(.65,1.35,12,.35,'착수 후 12주 시제품 계획임 · 단계별 검증 결과와 실행 환경 확보에 따라 조정 예정',14)
for x,w,v in [(.84,1,'기간'),(2.04,2.15,'개발 단계'),(4.45,4.15,'주요 구현 내용'),(8.65,3.8,'단계별 완료 기준')]:text(x,1.98,w,.4,v,15,True)
rows=[
 ('1–2주','실행 기반','캠페인·세션·Worker 배정\n입력 자원 예약·취소·복구','반복 실행·중단·복구 확인\n게임·QA 자원 분리'),
 ('3–4주','입력·녹화','창 캡처·실제 키보드/마우스 입력\nRoute 실행·영상 기록','입력으로 메뉴 진행\n영상·입력·경로 시간선 연결'),
 ('5–6주','인식·자동 플레이','OCR·템플릿·화면 상태 판단\nAgent·게임 Profile·기본 UI','동일 경로 10회 중\n8회 이상 자동 완료 목표'),
 ('7–8주','자동 프로파일링','FPS·CPU·메모리 자동 계측\n기준선 비교·이상 탐지·보고서','계측→비교→보고서 자동 완료\n미수집 지표·측정 오염 구분'),
 ('9–10주','Unity·원인 분석','내부 Counter·빌드/Commit 연결\n소스 후보 조사·로컬 LLM 연동','정상/결함 사례 대조\n원인 후보에 코드·증거 연결'),
 ('11–12주','재현·통합 검증','11주: 상태 복원·재현·보고서 보강\n12주: 두 게임·4인·장시간 검증','같은 Core로 두 게임 연결\n전체 자동화 흐름·재현 확인'),
]
for i,(a,b,c,e) in enumerate(rows):
 y=2.40+i*.66;rect(.65,y,12.03,.61)
 text(.84,y+.15,1.1,.4,a,16,True)
 text(2.04,y+.15,2.3,.4,b,17,True)
 text(4.45,y+.065,4.1,.53,c,14)
 text(8.65,y+.065,3.82,.53,e,14)
text(.65,6.65,12,.4,'핵심 중간 결과물: 8주차에 자동 계측·이상 탐지·기본 성능 보고서 연결',18,True)
text(.65,7.06,12,.28,'현재: 기반 준비 중 · 위 완료 기준은 향후 검증 목표임 · 12주는 시제품 범위이며 제품 출시 일정과 구분함',12)
p.save(out)
q=Presentation(out);assert len(q.slides)==8
assert all(before[i]==q.slides[i]._element.xml for i in range(8) if i!=idx)
with zipfile.ZipFile(out) as z:assert z.testzip() is None
im.save(root/'2주_마일스톤_미리보기.png')
print(out);print(f'PASS: milestone slide {idx+1} updated; other 7 slides unchanged; total 8 slides')
