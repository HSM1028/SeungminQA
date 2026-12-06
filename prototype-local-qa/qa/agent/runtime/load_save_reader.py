"""세이브 불러오기 사전 단계의 화면 읽기 래퍼와 요청 검사(U5 배선).

run_load_save가 요구하는 reader 모양을 카드 save_load 절(spec)과 perception.save_list·ocr로 만든다.
  reader.menu(image, state) -> (칸 글자, 강조 비율)   강조 비율은 칸 사각형 안의 menu_highlight 색 화소 비율(0~1)이다(아래).
  reader.title(image)       -> 제목 글자
  reader.rows(image)        -> (행 목록, 강조된 행|None)   강조된 행은 반드시 같은 목록 안의 같은 Row 객체다

메뉴 칸 강조: 메뉴 칸은 노란 테두리·글자라 행용 highlight(청록 HSV)가 아니라 카드의 menu_highlight(노란 HSV, min_frac)를 쓴다.
menu는 그 상태 칸 사각형(entries[state].rect)의 노란 화소 비율을 칸 글자와 함께 돌려준다. runtime/load_save.py의 _menu_ok는
menu_hl이 None이거나 menu_highlight.min_frac 미만이면 칸을 확인하지 못한 것으로 본다(알 수 없는 상태의 칸은 ('', None)).

OCR 객체는 주입한다: read(image) -> str, read_words(image, psm=6) -> list[Word]. 느린 스레드에서만 부른다(OCR이 하위 프로세스다).
"""
from __future__ import annotations

import re
from typing import Any, Callable, Optional

from agent.perception import save_list
from agent.perception.ocr import fuzzy
from agent.runtime.load_save import LoadSaveRequest, LoadSaveResult

_NO_COUNTS = {'mouse_left': 0, 'down': 0, 'point': 0, 'move': 0, 'escape': 0}


class SaveListReader:
    """카드 save_load 절(spec)과 OCR로 화면을 읽는다. spec은 읽기만 한다."""

    def __init__(self, spec: dict, ocr: Any) -> None:
        self._spec = spec
        self._ocr = ocr

    def menu(self, image, state: str) -> tuple[str, Optional[float]]:
        entry = (self._spec.get('entries') or {}).get(state)
        if not entry:
            return '', None
        mh = self._spec['menu_highlight']
        text = save_list.title_text(image, entry['rect'], self._ocr)
        return text, save_list.hsv_frac(image, entry['rect'], mh['hsv_lo'], mh['hsv_hi'])

    def title(self, image) -> str:
        return save_list.title_text(image, self._spec['title']['rect'], self._ocr)

    def rows(self, image) -> tuple[list, Optional[Any]]:
        lst = self._spec['list']
        part = save_list.crop(image, lst['rect'])
        if part.size == 0:
            return [], None
        words = self._ocr.read_words(part)
        rows = save_list.parse_rows(words, lst['rect'], image.shape, self._spec['name_pattern'],
                                    self._spec['time_regex'])
        hl_spec = {**lst, **(self._spec.get('highlight') or {})}      # rect·row_h는 list, hsv·min_frac·y_offset은 highlight
        return rows, save_list.highlighted_row(image, rows, hl_spec)


def build_reader(card: Any, spec: dict, ocr: Any = None) -> SaveListReader:
    """ocr를 안 주면 Tesseract를 만든다(게임 글자는 어두운 바탕이라 전처리를 거친다). 없으면 OcrUnavailable."""
    if ocr is None:
        from agent.perception.ocr import TesseractOcr
        ocr = TesseractOcr(lang=card.ocr_lang(), psm=7, preprocess=True)
    return SaveListReader(spec, ocr)


def build_request(spec: Optional[dict], name: Optional[str], time_text: Optional[str],
                  verify_only: bool = False) -> LoadSaveRequest:
    """CLI 값을 요청으로. 맞지 않으면 ValueError(세션 시작 전에 부른다).

    카드에 save_load 절이 없거나, 이름·시각 중 하나만 있거나(verify-only만 있는 것 포함), 이름이 카드 name_pattern에 안 맞거나,
    시각을 못 읽으면 ValueError다.
    """
    if spec is None:
        raise ValueError('이 게임 카드에는 save_load 절이 없어 --load-save를 쓸 수 없습니다')
    if not name and not time_text:
        raise ValueError('--load-save-verify-only에는 --load-save와 --load-save-time이 필요합니다')
    if not name or not time_text:
        raise ValueError('--load-save와 --load-save-time은 함께 줘야 합니다(이름과 시각 모두 필요)')
    if not re.fullmatch(spec['name_pattern'], name):
        raise ValueError(f"--load-save 이름 {name!r}이(가) 카드 name_pattern {spec['name_pattern']!r}에 맞지 않습니다")
    when = save_list.parse_cli_when(time_text)                    # 못 읽으면 ValueError
    return LoadSaveRequest(name=name, when=when, verify_only=bool(verify_only))


def dry_check(spec: dict, req: LoadSaveRequest, *, source: Any, classify: Callable, reader: Any, emit: Callable,
              clock: Callable[[], int], sleep: Callable[[float], None], stop: Callable[[], bool]) -> LoadSaveResult:
    """--dry-input: 입력 의도 0으로 시작 화면 판정과 메뉴 칸 글자 확인까지만 한다(행 클릭·메뉴 클릭 없음).

    새 프레임 start_stable_reads장이 같은 허용 시작 상태이고 신뢰도가 start_min_conf 이상이면 그 상태의 칸 글자를 읽어
    카드 text와 맞고 neighbors와 안 맞으면 verified(reason 'dry_input'). 강조는 호버가 없어 볼 수 없고 보지 않는다.
    시작 상태가 허용 밖이면 start_state_not_allowed, 시간(p0+p1) 안에 못 정하면 start_state_unstable(프레임이 없거나 낡았으면 frame_stale).
    emit(kind, data)로 load_save_step(begin)과 load_save_end를 낸다.
    """
    limits = {'p0': 2000, 'p1': 1500, 'frame_age': 1000, **(spec.get('limits_ms') or {})}
    start_states = list(spec.get('start_states') or [])
    min_conf = float(spec.get('start_min_conf', 0.9))
    need = int(spec.get('start_stable_reads', 3))
    poll_s = float(spec.get('poll_ms', 50)) / 1000.0
    t0 = clock()
    emit('load_save_step', {'phase': 'p0', 'action': 'begin',
                            'detail': {'name': req.name, 'when': list(req.when), 'verify_only': req.verify_only,
                                       'dry_input': True}})
    read: dict = {}
    state: Optional[str] = None
    run = 0
    last_id = None
    fresh = False
    result: Optional[tuple] = None                               # (result, reason, phase)
    while result is None:
        elapsed_ms = (clock() - t0) / 1e6
        if stop():
            result = ('stopped', 'stop', 'p0')
            break
        if elapsed_ms > limits['p0'] + limits['p1']:
            result = ('failed', 'start_state_unstable' if fresh else 'frame_stale', 'p0')
            break
        frame = source.latest()
        if frame is None or frame.frame_id == last_id:
            sleep(poll_s)
            continue
        last_id = frame.frame_id
        if frame.age_ms(clock()) > limits['frame_age']:
            run = 0
            continue
        fresh = True
        seen, conf = classify(frame.image)
        read['state'] = seen
        if seen not in start_states:
            result = ('failed', 'start_state_not_allowed', 'p0')
            break
        if conf < min_conf:
            run, state = 0, None
            continue
        run = run + 1 if seen == state else 1
        state = seen
        if run < need:
            continue
        entry = (spec.get('entries') or {}).get(seen) or {}
        text, _hl = reader.menu(frame.image, seen)
        read['menu_text'] = text
        ok = (fuzzy(text, entry.get('text', 'load game'), 1)
              and not any(fuzzy(text, n, 1) for n in entry.get('neighbors') or ()))
        result = ('verified', 'dry_input', 'p1') if ok else ('failed', 'menu_entry_not_confirmed', 'p1')
    elapsed = int((clock() - t0) // 1_000_000)
    out = LoadSaveResult(result=result[0], reason=result[1], phase=result[2], start_state=state or read.get('state'),
                         matched=None, counts=dict(_NO_COUNTS), read=read, elapsed_ms=elapsed)
    emit('load_save_end', {'result': out.result, 'reason': out.reason, 'phase': out.phase, 'matched': None,
                           'counts': out.counts, 'elapsed_ms': out.elapsed_ms})
    return out
