from pathlib import Path
from copy import deepcopy
import json, shutil
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.dml.color import RGBColor
from pptx.util import Pt

ROOT=Path(__file__).parent
SRC=ROOT/'v2_white'
OUT=ROOT/'v3_profiling';OUT.mkdir(exist_ok=True)
prs=Presentation(SRC/'SentinelQA_Portfolio_5min.pptx')
black=RGBColor(0,0,0)
changes={
 1:{
 '반복 플레이 및\n버그 재현 자동화':'게임 QA 및\n프로파일링 자동화',
 '실제 게임 조작·녹화·로그 수집·재현 보고서 생성이 목표임':'반복 플레이·성능 계측·분석·보고서 생성의 자동화가 목표임',
 '상태 확인':'자동 계측', '실패 재현':'분석·재현',
 },
 2:{
 '게임 QA의 반복 작업':'반복 플레이와 수작업 프로파일링',
 '멀티플레이는 인원·행동 순서·연결 상태에 따라 테스트 조합이 증가함':'빌드마다 반복되는 성능 측정·수치 정리·이상 구간 확인을 자동화하려는 목적임',
 '실패 조건 재현':'성능 수치 정리',
 '발생 당시의 조건과\n입력 순서 복원':'실행 구간별 수치 수집\n빌드 간 성능 비교',
 '증거 정리':'이상 구간 추적',
 '영상·로그·성능을\n같은 시점으로 연결':'프레임 저하·메모리 증가\n발생 시점과 원인 조사',
 '반복 플레이·실패 재현·보고서 생성의 자동화가 목표임':'실행부터 성능 분석·보고서 생성까지 자동화가 목표임',
 },
 3:{
 '실행·관측·분석 모듈 분리':'주력 목표: 프로파일링 완전 자동화',
 '목표 구조임  |  화살표: 실행 순서 및 관측 데이터 전달':'경로·성능 기준 설정 후 계측·집계·비교·보고서 생성을 자동 수행할 예정임',
 '경로 실행':'자동 계측', 'Route · 실제 입력':'실제 플레이 중 지표 수집',
 '상태 관측':'구간별 집계', '화면 · 로그 · 성능':'로딩·플레이 구간 분리',
 '실패 재현':'이상 탐지', '이상 구간 · 조건 복원':'기준선 비교 · 임계치 판정',
 '보고서 생성':'자동 보고서', '영상 · 절차 · 근거':'성능 추이 · 이상 구간',
 'Unity 선택 연동':'주요 측정 지표',
 '내부 상태 확인  +  테스트한 Commit의 코드·에셋 조사':'FPS·프레임 시간·CPU·메모리 / Unity 연동 시 GC·내부 Counter',
 '실행 기반':'외부 계측', 'C# / .NET · Route DSL':'PresentMon · 프로세스 지표',
 '관측 기술':'Unity 내부 계측', 'WGC · FFmpeg · OCR':'GC Alloc · Main Thread',
 '분석 확장':'통계·이상 탐지', 'Unity 계측 · Roslyn · 로컬 AI':'중앙값 · MAD · p95/p99',
 },
 4:{'게임 실행·조작':'자동 플레이','오류 발생 구간':'성능 계측','영상·로그 확인':'분석 보고서'},
 5:{
 '성공 판정·소스 추적·게임별 설정 분리':'자동 프로파일링 결과의 신뢰성 확보',
 '포트폴리오에서 다룰 주요 설계 항목임':'성능 수치의 자동 수집과 함께 비교 조건·측정 한계도 기록할 예정임',
 '입력 전송 ≠ 게임 성공':'게임과 QA 도구의 부하 구분',
 '화면·내부 상태로 결과를 별도 검증':'게임·캡처·QA·모델의 사용량을 각각 기록',
 '정확한 성공 판정':'도구 부하 구분',
 '오류 증거 ↔ 정확한 코드 버전':'참조 기준선 고정 후 동일 구간 비교',
 '테스트한 Commit에서 원인 후보와 근거 추적':'로딩·플레이 구간을 나누고 별도 평가 실행과 비교',
 '추적 가능한 분석':'성능 회귀 탐지',
 '공통 Core + 게임별 설정':'성능 이상 시점과 재현 증거 연결',
 'Profile · Route · 선택적 Adapter로 새 게임 연결':'영상·로그·입력·테스트한 Commit을 같은 기록에 연결',
 '교체 가능한 구조':'재현·원인 조사',
 '분석 원칙':'측정 한계',
 'AI 분석은 원인 후보임 · 근거와 반대 근거를 확인한 뒤 사람이 판단함':'미지원·미수집 지표는 정상 판정에서 제외함 · 공유 자원 간섭은 별도 검증 대상임',
 },
 6:{
 '관측과 증거':'자동 프로파일링',
 '화면 인식 · 이상 탐지\n기본 로컬 보고서':'계측·기준선·이상 탐지\n성능 보고서 자동 생성',
 },
 7:{
 'Windows QA 도구·재현 보고서·게임별 연결 설정을 제작할 예정임':'자동 프로파일링 도구·성능 분석 보고서·재현 증거를 결과물로 제작할 예정임',
 '재현 보고서':'성능·재현 보고서',
 '실패 구간':'성능 요약',
 '영상 · 스크린샷 · 시간선':'FPS · p95/p99 · 메모리 추이',
 '재현 조건':'이상 구간',
 '빌드 · 입력 · 경로 · 초기 상태':'기준선 이탈 · 발생 시점',
 '관측 근거':'재현 근거',
 '로그 · 성능 · 게임 상태':'영상 · 로그 · 빌드 · 입력',
 '재현성':'자동화',
 '동일 조건에서\n실패·증거 재확인':'설정 후 계측·분석·보고서\n수작업 없이 완료',
 '게임 실행 제어 · 영상·로그·성능 기록 통합 · 게임별 연동 구조':'프로파일링 자동화 · 성능 회귀 탐지 · 버그 재현 · 게임별 연동',
 }
}
def leaves(shapes):
    for q in shapes:
        if q.shape_type==MSO_SHAPE_TYPE.GROUP:yield from leaves(q.shapes)
        else:yield q
changed=[]
for i,s in enumerate(prs.slides,1):
    wanted=changes.get(i,{})
    found=set()
    for q in leaves(s.shapes):
        if not q.has_text_frame or q.text not in wanted:continue
        old=q.text;found.add(old);new=wanted[old]
        first=q.text_frame.paragraphs[0]
        pp=deepcopy(first._p.pPr) if first._p.pPr is not None else None
        rp=deepcopy(first.runs[0]._r.rPr) if first.runs and first.runs[0]._r.rPr is not None else None
        q.text_frame.clear()
        for j,t in enumerate(new.split('\n')):
            p=q.text_frame.paragraphs[0] if j==0 else q.text_frame.add_paragraph()
            if p._p.pPr is not None:p._p.remove(p._p.pPr)
            if pp is not None:p._p.insert(0,deepcopy(pp))
            r=p.add_run();r.text=t
            if rp is not None:r._r.insert(0,deepcopy(rp))
            p.font.color.rgb=black;r.font.color.rgb=black
            if i==3 and old=='내부 상태 확인  +  테스트한 Commit의 코드·에셋 조사':p.font.size=Pt(16)
            if i==5 and old.startswith('AI 분석은'):p.font.size=Pt(15)
            if i==6 and new=='자동 프로파일링':p.font.size=Pt(19)
            if i==7 and old=='동일 조건에서\n실패·증거 재확인':p.font.size=Pt(15)
        changed.append({'slide':i,'before':old,'after':new})
    assert found==set(wanted),f'Slide {i}: {set(wanted)-found}'

scripts=[
 'SentinelQA는 게임 QA와 프로파일링을 자동화하기 위한 사이드 프로젝트임.\n주력 목표 중 하나는 실제 플레이 중 성능을 측정하고, 분석과 보고서 작성까지 자동으로 처리하는 것임.\n반복 플레이와 버그 재현도 같은 실행 흐름에 연결할 예정임.',
 '게임 QA는 같은 경로 플레이뿐 아니라 성능 측정과 수치 정리가 반복되는 작업임.\n빌드가 바뀔 때마다 느려진 구간과 메모리 증가 시점을 다시 확인해야 함.\n수작업으로 모은 성능 기록은 당시 영상·로그와 연결하는 데도 시간이 듦.\n실행부터 성능 분석·보고서 생성까지 자동화하는 것이 목표임.',
 '프로파일링 완전 자동화가 주력 목표임.\n테스트 경로와 성능 기준을 설정하면 이후의 계측·집계·비교·보고서 생성을 자동 수행하는 범위임.\nFPS·프레임 시간·CPU·메모리를 수집하고 로딩과 실제 플레이 구간을 나눠 집계할 예정임.\n참조 기준선이나 사용자 기준을 벗어난 구간을 탐지해 성능 추이와 함께 보고서에 남길 예정임.\n외부 지표는 PresentMon과 프로세스 계측을 사용하며, Unity 연동 시 지원 Counter를 통해 GC Alloc·메인 스레드 지표를 추가할 예정임.',
 '[영상 60초 구간임. 실제 영상 미삽입 상태임. 자동 플레이·성능 계측·분석 보고서를 보여주는 구성을 권장함. 현재 기능의 완성을 증명하는 영상이 있다는 의미는 아님. 삽입할 영상에 따라 우측 문구를 수정해야 함.]',
 '자동 수집된 수치를 믿을 수 있도록 측정 조건을 함께 관리하는 설계임.\n게임과 캡처·QA·모델의 자원 사용량을 따로 기록할 예정임. 이 구분만으로 공유 GPU 등의 간섭이 제거되지는 않음.\n참조 기준선을 먼저 고정하고 같은 조건의 평가 실행을 별도로 비교함.\n이상이 생긴 시점의 영상·로그·입력·코드 버전을 묶어 재현과 원인 조사에 사용할 예정임.\n미지원 또는 미수집 지표는 정상으로 판정하지 않음.',
 '12주 시제품 개발 목표는 유지함.\n1~4주에 실행·입력·녹화를 준비하고, 5~8주에 자동 계측·기준선·이상 탐지·기본 성능 보고서를 연결할 예정임.\n9~11주에는 Unity 내부 계측과 코드 조사·재현을 보강하고, 12주에 두 게임·4인·장시간 실행을 검증할 예정임.\n현재는 데이터 계약·빌드·시험 구조가 마련된 단계임. 실제 입력·캡처 검증 대기로 W00 승인 보류 상태이며 자동 프로파일링의 실제 게임 검증도 남아 있음.',
 '최종 결과물은 자동 프로파일링 도구와 성능·재현 보고서임.\n보고서에는 FPS와 프레임 시간 분포, 메모리 추이, 기준선 이탈 구간을 기록할 예정임.\n이상 구간의 영상·로그·재현 조건과 선택적인 코드 후보도 함께 제공할 예정임.\n초기 설정 후 계측·분석·보고서를 수작업 없이 완료하는 것을 자동화 완료 기준으로 삼음.\n같은 Core로 두 게임 연결 및 4인·장시간 검증도 함께 진행할 예정임.'
]
manifest=json.loads((SRC/'presentation_manifest.json').read_text(encoding='utf-8'))
for i,s in enumerate(prs.slides):
    m=manifest[i];m['script']=scripts[i]
    if i in (0,1,2,4,5,6):m['source']+='; 기획서 v3.0 §§13.1–13.6,14.1–14.5; 사용자 요청: 프로파일링 완전 자동화를 주력 목표로 강조'
    extra='\n보충 설명: 외부 FPS는 수집기와 실행 환경의 지원 범위에 따름. Unity GC Alloc은 프로젝트 연동과 지원 Counter가 필요함. 참조 Run과 평가 Run은 분리하며 평가 표본을 기준선에 합치지 않음. 자동화 범위는 초기 경로·기준 설정 이후의 처리임. 품질·출시 승인이나 무조건적인 자동 원인 확정은 포함하지 않음.' if i in (2,4) else ''
    s.notes_slide.notes_text_frame.text=f'[{i+1}/7] {m["section"]}\n권장 시간: {m["seconds"]}초 | 누적: {m["interval"]}\n\n발표 원고\n{m["script"]}\n\n근거 (발표에서 읽지 않음)\n{m["source"]}{extra}\n현재 상태는 2026-09-10 확인한 자료 및 2026-09-06 R2 기록 기준임. 기능 설명은 개발 목표이며 실제 게임 성능 검증 완료를 뜻하지 않음.'
    for q in leaves(s.notes_slide.shapes):
        if q.has_text_frame:
            for p in q.text_frame.paragraphs:
                p.font.color.rgb=black
                for r in p.runs:r.font.color.rgb=black
prs.core_properties.subject='5분 발표 · 프로파일링 완전 자동화 강조 · 설명 220초 + 영상 60초 + 여유 20초'
prs.save(OUT/'SentinelQA_Portfolio_5min.pptx')
(OUT/'presentation_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'revision_changes.json').write_text(json.dumps(changed,ensure_ascii=False,indent=2),encoding='utf-8')
md='# SentinelQA · 프로파일링 자동화 강조본\n\n흰색 배경·검정 글자·문서체 유지함. 7장 구성임.\n설명 220초 + 영상 60초 + 전환·호흡 여유 20초로 배정함. 실측 발화 시간은 아님.\n완전 자동화는 초기 경로·성능 기준 설정 이후 계측·집계·비교·이상 탐지·보고서 생성을 자동 처리하는 목표임.\n\n'
for m in manifest:md+=f'## {m["slide"]}. {m["section"]} · {m["seconds"]}초 ({m["interval"]})\n\n{m["script"]}\n\n'
md+='## 영상 삽입\n\n4번 슬라이드 중앙 자리표시자에 60초 영상을 추가할 예정임.\n위치: 왼쪽 0.70인치, 위쪽 1.90인치. 크기: 8.80 × 4.95인치, 16:9.\n중앙 그룹 제거 후 삽입 → 비디오 → 이 장치에서 추가. 우측 문구는 실제 영상 내용에 맞게 수정 필요함.\n\n## 근거\n\n'
for m in manifest:md+=f'- 슬라이드 {m["slide"]}: {m["source"]}\n'
(OUT/'발표원고_및_영상삽입안내.md').write_text(md,encoding='utf-8')
shutil.copy2(SRC/'verify_presentation.py',OUT/'verify_presentation.py')
for s in prs.slides:
    assert str(s.background.fill.fore_color.rgb)=='FFFFFF'
    for q in leaves(s.shapes):
        if q.has_text_frame:
            for p in q.text_frame.paragraphs:
                assert str(p.font.color.rgb)=='000000'
                for r in p.runs:assert str(r.font.color.rgb)=='000000'
print(json.dumps({'output':str(OUT),'slides':len(prs.slides),'text_changes':len(changed),'timing':sum(m['seconds'] for m in manifest)+20},ensure_ascii=False))
