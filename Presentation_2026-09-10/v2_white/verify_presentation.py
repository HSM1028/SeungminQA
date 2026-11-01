from pathlib import Path
import json, hashlib, re
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader

p=Path(__file__).parent
prs=Presentation(p/'SentinelQA_Portfolio_5min.pptx')
manifest=json.loads((p/'presentation_manifest.json').read_text(encoding='utf-8'))
assert len(prs.slides)==7
assert sum(x['seconds'] for x in manifest)==280
assert manifest[3]['seconds']==60
assert abs(prs.slide_width/prs.slide_height-16/9)<.001
def leaves(shapes):
    for s in shapes:
        if s.shape_type==MSO_SHAPE_TYPE.GROUP:yield from leaves(s.shapes)
        else:yield s
issues=[]
counts=[]
for n,s in enumerate(prs.slides,1):
    assert s.has_notes_slide and '발표 원고' in s.notes_slide.notes_text_frame.text
    assert manifest[n-1]['script'] in s.notes_slide.notes_text_frame.text
    for q in leaves(s.shapes):
        if q.left<0 or q.top<0 or q.left+q.width>prs.slide_width+9144 or q.top+q.height>prs.slide_height+9144:
            issues.append({'slide':n,'shape':q.name,'issue':'outside_slide'})
    counts.append(sum(1 for q in leaves(s.shapes) if q.has_text_frame and q.text.strip()))
assert not issues,issues
pdf=pdfium.PdfDocument(p/'SentinelQA_Portfolio_5min.pdf')
assert len(pdf)==7
preview=p/'preview';preview.mkdir(exist_ok=True)
font=ImageFont.truetype('C:/Windows/Fonts/malgun.ttf',20)
sheet=Image.new('RGB',(1648,2080),'#e5ebe9')
d=ImageDraw.Draw(sheet)
for i,page in enumerate(pdf):
    im=page.render(scale=1.5).to_pil().convert('RGB')
    im.save(preview/f'slide-{i+1:02d}.png')
    im.thumbnail((792,446))
    x=20+(i%2)*816;y=20+(i//2)*510
    sheet.paste(im,(x,y));d.text((x,y+454),f'{i+1:02d}  {manifest[i]["section"]}  ·  {manifest[i]["seconds"]}초',font=font,fill='#182d3e')
sheet.save(p/'SentinelQA_Slides_Overview.png')
reader=PdfReader(p/'SentinelQA_Portfolio_5min.pdf')
for i,page in enumerate(reader.pages):
    t=page.extract_text()
    assert 'SENTINELQA' in t or 'SentinelQA' in t
    assert '\ufffd' not in t
    (preview/f'slide-{i+1:02d}.txt').write_text(t,encoding='utf-8')
result={'slides':7,'editable_text_shapes_per_slide':counts,'speaker_notes':'7/7','aspect_ratio':'16:9','speaking_seconds':220,'video_seconds':60,'buffer_seconds':20,'out_of_bounds_shapes':issues,'pdf_export':'Microsoft PowerPoint native UI','pdf_pages':len(pdf),'video_embedded':False,'visual_review':'pending','sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [p/'SentinelQA_Portfolio_5min.pptx',p/'SentinelQA_Portfolio_5min.pdf']}}
(p/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
