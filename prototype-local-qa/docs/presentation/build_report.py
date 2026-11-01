from pathlib import Path
import json
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.xmlchemy import OxmlElement

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = ROOT / 'artifacts/qwen-player/live-smoke-09'
DATA = json.loads((RUN / 'review-summary.json').read_text(encoding='utf-8'))
PPT = Presentation()
PPT.slide_width, PPT.slide_height = Inches(13.333333), Inches(7.5)
PPT.core_properties.title = 'SeungminQA 프로토타입 개발 보고서'
PPT.core_properties.subject = '개발 내용, 겪은 어려운 점, 해결 방안'
PPT.core_properties.author = 'SeungminQA'
PPT.core_properties.keywords = 'Qwen, local model, game QA, prototype'
BG, PANEL, WHITE, MUTED, LINE = '191919', '222222', 'F4F4F4', 'BEBEBE', '545454'

def rect(s, x, y, w, h, fill=PANEL, line=None):
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor.from_string(fill)
    if line:
        sh.line.color.rgb = RGBColor.from_string(line); sh.line.width = Pt(.6)
    else: sh.line.fill.background()
    return sh

def text(s, txt, x, y, w, h, size=18, bold=False, color=WHITE, font='맑은 고딕'):
    sh = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = sh.text_frame; tf.clear(); tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(txt.split('\n')):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line; p.font.name = font; p.font.size = Pt(size); p.font.bold = bold
        p.font.color.rgb = RGBColor.from_string(color); p.line_spacing = 1.16
        p.space_after = Pt(5)
        # Explicit East Asian typeface avoids theme-dependent Korean substitution.
        for r in p.runs:
            pr = r._r.get_or_add_rPr()
            ea = OxmlElement('a:ea'); ea.set('typeface', font); pr.append(ea)
    return sh

def slide(section, title, number, subtitle=None):
    s = PPT.slides.add_slide(PPT.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = RGBColor.from_string(BG)
    text(s, 'SEUNGMINQA  /  ' + section, .6, .28, 11, .3, 11, color=MUTED, font='Consolas')
    text(s, title, .6, .77, 12.1, .65, 29, True)
    if subtitle: text(s, subtitle, .6, 1.42, 12.1, .45, 15, color=MUTED)
    rect(s, .6, 7.12, 12.1, .009, LINE)
    text(s, 'LOCAL MODEL · REAL GAME · PROTOTYPE  |  2026.09.17', .6, 7.23, 10.6, .18, 9, color=MUTED, font='Consolas')
    text(s, f'{number:02d} / 05', 11.8, 7.22, .9, .2, 10, color=MUTED, font='Consolas')
    return s

def notes(s, content):
    s.notes_slide.notes_text_frame.text = content + '\n\n근거: ' + str(RUN / 'review-summary.json') + '\n' + str(ROOT / 'docs/QWEN_FIRST_REPORT.html')

# 1. Development overview with editable architecture and actual GUI.
s = slide('01 DEVELOPMENT', '로컬 Qwen 기반 게임 QA 프로토타입 개발', 1,
          '실제 화면을 보고 행동을 선택하고, Windows 입력과 영상 기록까지 연결')
flow = [('GUI 설정', '모델 · 행동 수 · 기한'), ('화면 관측', '게임 캡처 + OCR'), ('로컬 Qwen', '단일 행동 선택'), ('입력 실행', '검증 → 입력 → 해제'), ('증거 저장', 'MP4 · 응답 · 로그')]
for i, (title, caption) in enumerate(flow):
    x = .6 + i * 2.46
    rect(s, x, 2.02, 2.24, .83, PANEL, LINE)
    text(s, title, x+.13, 2.11, 1.98, .27, 16, True)
    text(s, caption, x+.13, 2.5, 2.0, .22, 11, color=MUTED)
    if i < 4: text(s, '›', x+2.29, 2.26, .18, .35, 20)
s.shapes.add_picture(str(ROOT/'artifacts/qwen-player/final-ui-check-v2/01-qwen-player.png'), Inches(.6), Inches(3.07), width=Inches(5.75))
text(s, '실제 구현된 Studio GUI', .6, 6.94, 5.75, .17, 9, color=MUTED)
for y, heading, body in [
    (3.1, '반복 작업을 저렴하게 대체', 'Qwen3.5 4B를 로컬 LM Studio에서 실행\n외부 추론 서비스 없이 화면과 행동을 연결'),
    (4.3, '실제 게임 입력', 'WASD·상대 마우스·좌클릭 실행 경로 구현\n행동마다 입력을 해제하고 새 화면을 관측'),
    (5.5, 'GUI와 실행 기록', '시작·중단·실행 한도 설정 및 보고서 열기\n원본 응답·입력 기록·게임 영상 보관')]:
    text(s, heading, 6.75, y, 5.95, .43, 21, True)
    text(s, body, 6.75, y+.45, 5.95, .68, 16, color=MUTED)
notes(s, '개발 목표는 저렴한 로컬 모델로 반복적인 게임 QA 노동을 줄이는 것이다. 현재는 특정 승인 CGW 빌드용 별도 실험 경로다. 기존 GUI의 임의 빌드·시나리오와 실게임 실행기의 통합은 아직 없다. 게임 내부 API로 진행을 강제하지 않았다.')

# 2. Embedded presentation excerpt.
s = slide('01 DEVELOPMENT / DEMO', '실제 게임 플레이 시연', 2, '발표용 48초 발췌 · 원본 12~60초 구간 · 재생 속도 변경 없음')
s.shapes.add_movie(str(RUN/'demo-excerpt.mp4'), Inches(.6), Inches(1.85), Inches(9.05), Inches(5.090625),
                   poster_frame_image=str(RUN/'007-after.png'), mime_type='video/mp4')
text(s, '전체 실행 결과', 10.05, 1.95, 2.7, .4, 20, True)
for y, value, label in [(2.6,'45회','Qwen 판단'),(3.55,'17 / 24회','W 전진 / 시점 회전'),(4.5,'2회','메뉴 좌클릭')]:
    text(s, value, 10.05, y, 2.7, .49, 26, True)
    text(s, label, 10.05, y+.46, 2.7, .26, 13, color=MUTED)
text(s, '슬라이드쇼에서\n영상을 클릭하여 재생', 10.05, 5.65, 2.7, .65, 15)
text(s, '무음 · 약 5.98fps\n수치는 전체 원본 기준', 10.05, 6.42, 2.7, .58, 12, color=MUTED)
notes(s, '영상은 PPT 내부에 포함되어 외부 MP4 경로에 의존하지 않는다. 실게임 Basecamp에서 W 이동과 상대 마우스 회전을 확인했다. A/S/D는 이번 실행에서 선택되지 않았다. 좌클릭 2회는 HOST 및 Start 메뉴다. 월드 오브젝트 상호작용 성공은 미검증이다. 영상 수집 FPS와 게임 FPS는 다르다.')

# 3. Difficulties: observations, without exaggerated claims.
s = slide('02 DIFFICULTIES', '개발 중 겪은 어려운 점', 3, '작은 로컬 모델의 판단 오류와 실제 Windows 입력 환경을 함께 다뤄야 했음')
cards = [
    ('01', '행동 출력 형식이 불안정', '클릭 대상 ID에 설명문을 붙이거나\n대상을 비운 채 클릭을 요청함.', '실행 가능한 명령으로 바로 사용할 수 없음'),
    ('02', '화면 요소를 잘못 해석', 'HUD 글자를 버튼으로 오인하고\n메뉴 클릭과 월드 상호작용을 혼동함.', '잘못된 위치에 클릭을 보낼 위험'),
    ('03', '포커스와 입력 소유권 문제', 'Windows가 포커스 전환을 막거나\n사용자 조작이 시험에 섞일 수 있음.', '다른 창 입력 및 결과 오염 방지 필요'),
    ('04', '반복 행동과 낮은 탐색 품질', '벽 앞에서 전진·회전을 반복하고\n후반에는 바닥을 계속 바라봄.', '입력 성공만으로 유용한 탐색을 보장 못함')]
for i, (num, title, problem, impact) in enumerate(cards):
    x, y = .6 + (i%2)*6.2, 2.0 + (i//2)*2.4
    rect(s, x, y, 5.9, 2.14, PANEL, LINE)
    text(s, num, x+.22, y+.19, .5, .4, 20, color=MUTED, font='Consolas')
    text(s, title, x+.86, y+.18, 4.8, .4, 20, True)
    text(s, problem, x+.23, y+.77, 5.45, .79, 18)
    text(s, impact, x+.23, y+1.67, 5.45, .28, 14, color=MUTED)
notes(s, '출력 형식 오류: live-smoke-06의 target 설명문, live-smoke-08의 빈 target. HUD 오인식: live-smoke-07. 포커스 차단은 초기 live-smoke-01에서 관측. 사용자 개입이 보고된 초기 기록은 자율 플레이 검증에서 제외. 최종 live-smoke-09에도 벽·바닥 반복 관측이 남아 있다.')

# 4. Solutions matched to the previous slide, with honest remaining limitations.
s = slide('03 SOLUTIONS', '문제별 해결 방안과 적용 결과', 4)
columns = [.6, 3.0, 10.5]
text(s, '문제', columns[0]+.12, 1.64, 2.1, .3, 15, True)
text(s, '적용한 해결 방안', columns[1]+.12, 1.64, 7.0, .3, 15, True)
text(s, '현재 상태', columns[2]+.12, 1.64, 2.0, .3, 15, True)
rows = [
    ('출력 형식 오류', '화면에서 확인한 메뉴 후보를 click_T0처럼 단일 행동으로 제공\n허용된 행동·값만 통과시키고 잘못된 출력은 실행하지 않음', '적용 완료'),
    ('클릭 대상 오인식', '메뉴 클릭을 HOST / Start OCR 후보로 제한하고 다시 확인\n월드 중앙 좌클릭은 별도 행동으로 구분', '구분 적용\n월드 성공 미검증'),
    ('입력 제어와 개입', 'PID·창·전경 상태 검사, 20~500ms 입력 후 해제\nF8·watchdog·중단 파일 및 새 실행별 저장·영상 분리', '해제 오류 0\n43개 실제 기록'),
    ('반복 행동·탐색', '목표를 방 안의 짧은 이동·회전 시연으로 축소\n이전 행동과 화면 변화량을 다음 모델 판단에 제공', '부분 개선\n반복 관측 잔존')]
for i, (problem, solution, state) in enumerate(rows):
    y = 2.03 + i*1.04
    rect(s, .6, y, 12.1, .98, PANEL if i%2==0 else BG)
    text(s, problem, .73, y+.24, 2.1, .57, 16, True)
    text(s, solution, 3.12, y+.18, 7.0, .70, 16)
    text(s, state, 10.62, y+.18, 2.0, .72, 15, color=MUTED)
rect(s, .6, 6.37, .04, .52, WHITE)
text(s, '확보한 성과: 실제 이동·회전 시연   /   남은 과제: 월드 상호작용과 안정적인 자율 탐색', .8, 6.43, 11.85, .42, 16, True)
notes(s, '단위/통합 검사: Python 36/36, 기존 .NET 실행기 19/19, GUI Headless 14/14 PASS. 실제 43개 입력 해제 기록과 watchdog 오류 0. 관측 후 판단 대기 평균 1.817초는 OCR+Qwen 합계다. 변화량은 축소 회색조 이미지의 절대 차이 평균으로, 이동 거리나 충돌의 확정 판정이 아니다. 정식 W00의 두 PC Gate와 독립 승인 대체 자료가 아니다.')

# 5. Full embedded source video, kept with the presentation.
s = slide('01 DEVELOPMENT / FULL VIDEO', '첨부 영상 · 전체 실행 원본', 5,
          '2분 43초 · 메뉴 진입부터 종료까지 · 후반의 반복 행동도 포함')
s.shapes.add_movie(str(RUN/'gameplay.mp4'), Inches(2.14), Inches(1.83), Inches(9.05), Inches(5.090625),
                   poster_frame_image=str(RUN/'005-before.png'), mime_type='video/mp4')
text(s, '무음\n원본 영상', .6, 2.07, 1.3, .65, 15, color=MUTED)
text(s, '클릭하여\n재생', 11.53, 2.07, 1.2, .65, 15, color=MUTED)
notes(s, '전체 원본은 live-smoke-09/gameplay.mp4, 163.08초, H.264, 1280×720, 무음. 45회 판단 한도에서 STEP_LIMIT으로 종료했다. 이는 목표 완료 판정이 아니다. live-smoke-08에서 새로 시작한 PID 88548을 메뉴에서 이어받았으며 08의 실제 입력은 0회였다. 모든 원본 기록은 run 폴더에 보존되어 있다.')

OUT.mkdir(parents=True, exist_ok=True)
path = OUT/'SeungminQA_프로토타입_개발보고서.pptx'
PPT.save(path)
print(path)
