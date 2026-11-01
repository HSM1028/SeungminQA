from pathlib import Path
import json, shutil
from copy import deepcopy
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE_TYPE, MSO_SHAPE
from pptx.util import Pt
from pptx.oxml.xmlchemy import OxmlElement

ROOT=Path(__file__).parent
OUT=ROOT/'v2_white';OUT.mkdir(exist_ok=True)
prs=Presentation(ROOT/'SentinelQA_Portfolio_5min.pptx')
black=RGBColor(0,0,0);white=RGBColor(255,255,255)
replacements={
 'GAME QA AUTOMATION':'게임 QA 자동화',
 '반복 플레이를\n재현 가능한 증거로':'반복 플레이 및\n버그 재현 자동화',
 '실제 입력 · 영상 · 로그 · 성능을 연결하는 자동 QA 플랫폼':'실제 게임 조작·녹화·로그 수집·재현 보고서 생성이 목표임',
 'Windows 우선   /   Unity 선택 연동':'Windows 우선 개발   /   Unity 연동은 선택 사항임',
 'PLAY':'자동 플레이','OBSERVE':'상태 확인','REPRODUCE':'실패 재현',
 '반복 실행과 증거 정리에서 시작한 문제':'게임 QA의 반복 작업',
 '멀티플레이에서는 인원·행동 순서·연결 상태에 따라 테스트 조합이 늘어납니다.':'멀티플레이는 인원·행동 순서·연결 상태에 따라 테스트 조합이 증가함',
 '반복 플레이 → 재현 → 보고서까지 하나의 캠페인으로':'반복 플레이·실패 재현·보고서 생성의 자동화가 목표임',
 '실행과 관측을 분리하고, 증거로 연결합니다':'실행·관측·분석 모듈 분리',
 '목표 구조  |  화살표는 실행 순서와 관측 데이터의 전달을 나타냅니다.':'목표 구조임  |  화살표: 실행 순서 및 관측 데이터 전달',
 '영상 관찰 포인트':'영상 주요 내용',
 '게임 실행과 조작':'게임 실행·조작','오류가 발생한 순간':'오류 발생 구간','남겨진 증거 확인':'영상·로그 확인',
 '영상 내용에 맞춰 우측 안내 문구를 수정할 수 있습니다.':'영상 미삽입 상태임\n추후 1분 영상 추가 예정',
 '검증 신뢰성과 게임 확장성을 설계합니다':'성공 판정·소스 추적·게임별 설정 분리',
 '개별 자동화 기능을 연결할 때 해결해야 할 세 가지 설계 과제':'포트폴리오에서 다룰 주요 설계 항목임',
 'AI 출력은 근거·반대 근거를 포함한 가설이며, 사람이 검토합니다.':'AI 분석은 원인 후보임 · 근거와 반대 근거를 확인한 뒤 사람이 판단함',
 '12주 시제품 계획: 실행에서 실제 게임 검증까지':'12주 시제품 개발 일정',
 '착수 후 상대 일정  |  환경 확보와 단계별 검증을 전제로 한 목표입니다.':'착수 시점 기준임  |  환경 확보 및 단계별 검증 결과에 따라 조정 예정',
 '현재 · 기반 준비 단계':'현재: 기반 준비 중',
 '데이터 계약·빌드·시험 뼈대 마련\n실제 입력·캡처 환경 검증 대기 → W00 승인 보류':'데이터 계약·빌드·시험 구조가 마련된 상태임\n실제 입력·캡처 환경 검증 대기 중임 (W00 승인 보류)',
 '목표 결과물: 검토하고 재현할 수 있는 QA 도구':'최종 결과물 및 검증 기준',
 'Windows 실행 도구 + 증거 보고서 + 게임별 연결 설정':'Windows QA 도구·재현 보고서·게임별 연결 설정을 제작할 예정임',
 'EVIDENCE REPORT':'재현 보고서','목표 구성 예시':'보고서 구성안',
 '완료를 증명할 기준':'시제품 완료 기준',
 '포트폴리오 핵심 역량':'주요 개발 항목',
 '실행 제어 · 관측 데이터 통합 · 확장 가능한 아키텍처':'게임 실행 제어 · 영상·로그·성능 기록 통합 · 게임별 연동 구조',
}
def leaves(shapes):
    for q in shapes:
        if q.shape_type==MSO_SHAPE_TYPE.GROUP:yield from leaves(q.shapes)
        else:yield q
changed=[]
for n,s in enumerate(prs.slides,1):
    s.background.fill.solid();s.background.fill.fore_color.rgb=white
    for q in leaves(s.shapes):
        if q.has_text_frame:
            old=q.text
            if old in replacements:
                new=replacements[old];p0=q.text_frame.paragraphs[0]
                template=deepcopy(p0._p.pPr) if p0._p.pPr is not None else None
                rp=deepcopy(p0.runs[0]._r.rPr) if p0.runs and p0.runs[0]._r.rPr is not None else None
                q.text_frame.clear()
                for j,line in enumerate(new.split('\n')):
                    p=q.text_frame.paragraphs[0] if j==0 else q.text_frame.add_paragraph()
                    if p._p.pPr is not None:p._p.remove(p._p.pPr)
                    if template is not None:p._p.insert(0,deepcopy(template))
                    run=p.add_run();run.text=line
                    if rp is not None:run._r.insert(0,deepcopy(rp))
                changed.append({'slide':n,'before':old,'after':new})
            for p in q.text_frame.paragraphs:
                p.font.color.rgb=black
                for r in p.runs:r.font.color.rgb=black
        if q.shape_type==MSO_SHAPE_TYPE.AUTO_SHAPE:
            small=q.width<120000 or q.height<100000
            symbol=q.auto_shape_type in [MSO_SHAPE.RIGHT_ARROW,MSO_SHAPE.ISOSCELES_TRIANGLE]
            q.fill.solid();q.fill.fore_color.rgb=black if (small or symbol) else white
            if small or symbol:q.line.fill.background()
            else:q.line.color.rgb=black;q.line.width=Pt(.7)
            spPr=q._element.spPr
            for child in list(spPr):
                if child.tag.endswith('}effectLst') or child.tag.endswith('}effectDag'):spPr.remove(child)
            spPr.append(OxmlElement('a:effectLst'))

note_texts=[
 'SentinelQA는 실제 게임의 반복 플레이와 버그 재현을 자동화하기 위한 사이드 프로젝트임.\n오류 시점의 영상·로그·성능 기록을 모아 재현 보고서로 남기는 것이 목표임.\nWindows를 우선 대상으로 개발하며, Unity 프로젝트 연동은 선택 기능임.',
 '게임 QA는 동일 경로 플레이, 실패 조건 재현, 영상·로그 정리가 반복되는 작업임.\n멀티플레이는 인원·행동 순서·연결 상태에 따라 테스트 조합이 증가함.\n이 반복 작업을 자동화해 수작업에 드는 시간을 줄이려는 목적임.\n재미·사용자 경험에 대한 최종 판단은 사람이 담당함.',
 '실행·관측·분석의 책임을 분리한 구조임.\n정해진 경로에 따라 실제 키보드·마우스 입력을 보내고 화면 상태를 확인하는 방식임.\n영상·로그·성능은 같은 시간선에 기록할 예정임.\n이상 구간을 보존한 뒤 당시 조건을 복원해 재현하는 흐름임.\nC#/.NET은 제어·데이터 계약에 사용하며, WGC·FFmpeg는 캡처·녹화에 사용할 예정임.\nUnity 연동 시 내부 상태 확인과 테스트한 Commit의 코드 조사까지 추가할 예정임.',
 '[영상 60초 구간임. 현재 영상 미삽입 상태임. 중앙 영역에 16:9 영상을 추가하고 길이를 60초로 맞출 예정임. 우측 문구는 실제 영상 내용에 맞게 수정 필요함.]',
 '입력 전송 여부와 게임 내 성공 여부를 별도로 판정하는 설계임.\n오류 증거는 테스트한 정확한 코드 버전과 연결할 예정임.\nAI 분석은 근거와 반대 근거를 포함한 원인 후보이며, 최종 판단은 사람이 담당함.\n게임별 조작·경로·연동 코드는 공통 Core와 분리함.\n새 게임 연결 시 Core 수정 없이 Profile·Route·Adapter를 추가하는 것이 목표임.',
 '착수 이후 12주 시제품 개발을 목표로 한 일정임.\n1~4주는 실행·입력·녹화, 5~8주는 화면 인식·이상 탐지·기본 보고서에 해당함.\n9~11주는 Unity·소스 조사·재현, 12주는 두 게임과 4인 환경 검증 예정임.\n현재 데이터 계약·빌드·시험 구조가 마련된 상태임.\n실제 입력·캡처 환경 검증이 남아 있어 W00 승인은 보류 상태임.\n12주는 시제품 목표이며 제품 릴리스 일정과는 구분됨.',
 '최종 결과물은 Windows QA 도구, 재현 보고서, 게임별 연결 설정임.\n보고서에는 실패 영상·재현 조건·로그·성능 기록을 담을 예정임.\n프로젝트 연동 시 관련 코드 후보와 근거를 추가할 예정임.\n동일 조건의 실패 재현, 같은 Core로 두 게임 연결, 4인·장시간 실행 검증이 시제품 완료 기준임.\n주요 개발 항목은 게임 실행 제어, 관측 기록 통합, 게임별 연동 구조임.'
]
manifest=json.loads((ROOT/'presentation_manifest.json').read_text(encoding='utf-8'))
md='# SentinelQA · 발표 메모 및 영상 삽입 안내\n\n흰색 배경·검정 글자 적용본임. 본문과 발표 메모는 짧은 문서체로 정리함.\n발표 구성은 설명 220초 + 영상 60초 + 전환·호흡 여유 20초임. 시간은 리허설 목표이며 실측값은 아님.\n\n'
for i,s in enumerate(prs.slides):
    m=manifest[i];m['script']=note_texts[i]
    s.notes_slide.notes_text_frame.text=f'[{i+1}/7] {m["section"]}\n권장 시간: {m["seconds"]}초 | 누적: {m["interval"]}\n\n발표 원고\n{note_texts[i]}\n\n진행 안내\n설명 220초 + 영상 60초 + 전환 여유 20초로 구성함. 자동 슬라이드 넘김은 미설정임.\n\n근거 (발표에서 읽지 않음)\n{m["source"]}\n현재 상태는 2026-09-10 확인한 소스 및 2026-09-06 R2 기록 기준임. 계획과 제품 실행 결과는 구분함.'
    for q in leaves(s.notes_slide.shapes):
        if q.has_text_frame:
            for p in q.text_frame.paragraphs:
                p.font.color.rgb=black
                for r in p.runs:r.font.color.rgb=black
    md+=f'## {i+1}. {m["section"]} · {m["seconds"]}초 ({m["interval"]})\n\n{note_texts[i]}\n\n'
md+='## 영상 삽입\n\n4번 슬라이드 중앙에 16:9 영상 영역이 마련된 상태임.\n중앙 자리표시자 그룹을 제거한 후 삽입 → 비디오 → 이 장치에서 파일 추가.\n위치: 왼쪽 0.70인치, 위쪽 1.90인치. 크기: 8.80 × 4.95인치. 길이: 60초.\n\n## 근거\n\n'
for m in manifest:md+=f'- 슬라이드 {m["slide"]}: {m["source"]}\n'
prs.save(OUT/'SentinelQA_Portfolio_5min.pptx')
(OUT/'presentation_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'발표원고_및_영상삽입안내.md').write_text(md,encoding='utf-8')
(OUT/'revision_changes.json').write_text(json.dumps(changed,ensure_ascii=False,indent=2),encoding='utf-8')
shutil.copy2(ROOT/'verify_presentation.py',OUT/'verify_presentation.py')
check=Presentation(OUT/'SentinelQA_Portfolio_5min.pptx')
for s in check.slides:
    assert s.background.fill.fore_color.rgb==white
    for q in leaves(s.shapes):
        if q.has_text_frame:
            assert '합니다' not in q.text and '습니다' not in q.text
            for p in q.text_frame.paragraphs:
                assert p.font.color.rgb==black
                for r in p.runs:assert r.font.color.rgb==black
print(json.dumps({'slides':len(check.slides),'revised_texts':len(changed),'backgrounds':'all FFFFFF','text':'all 000000','output':str(OUT)},ensure_ascii=False))
