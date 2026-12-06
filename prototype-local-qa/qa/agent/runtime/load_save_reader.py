"""세이브 불러오기 사전 단계의 화면 읽기 래퍼와 요청 검사(U5 배선).

run_load_save가 요구하는 reader 모양을 카드 save_load 절(spec)과 perception.save_list·ocr로 만든다.
  reader.menu(image, state) -> (칸 글자, 강조 비율, 노란 중심 y)   강조 비율은 칸 사각형 안의 menu_highlight 색 화소 비율(0~1),
                                중심 y는 그 노란 화소들의 세로 중심(프레임 대비 비율, 없으면 None)이다(아래).
  reader.menu_neighbors(image, state) -> 이웃 칸 사각형(카드 neighbor_rects[state])들의 노란 비율 최댓값(사각형이 없으면 None)
  reader.menu_light(image, state)     -> (강조 비율, 노란 중심 y, 이웃 노란 비율)  OCR 없는 가벼운 계산. 클릭 직전 재확인용
  reader.title(image)       -> 제목 글자
  reader.rows(image)        -> (행 목록, 강조된 행|None)   강조된 행은 반드시 같은 목록 안의 같은 Row 객체다
  reader.row_light(image, y) -> 줄 y만 강조됐는가(bool)    OCR 없음. 클릭 직전 재확인용
  reader.row_strip(image, y) -> 줄 y 띠의 회색조 64x16 배열|None,  reader.row_diff(strip, image, y) -> 평균 절대 차이(0~1)
                                P4 확정 프레임의 띠와 클릭 직전 프레임의 띠를 비교해 목록이 움직였거나 줄 내용이 바뀐 것을 잡는다.
                                다만 이웃 줄끼리의 실측 차이가 0.026~0.095라 띠 비교만으로는 한 줄 밀림을 못 막을 수 있다
  reader.row_neighbor_min(image, y) -> 줄 y 띠가 위·아래 이웃 띠와 다른 정도의 최솟값|None. 띠 비교가 이웃과 구분되는지 재는 자기 보정
  reader.row_recheck(image, y, name, when) -> (ok, 정보)   줄 y의 띠만 잘라 OCR로 다시 읽어 이름 정확 일치·시각 일치·min_conf를 본다
                                (OCR 있음, 행 클릭 직전에만 부른다). 거짓의 정보는 {'why': 'row_text_mismatch'|'row_recheck_failed', ...}
  reader.title_strip(image) -> 제목 영역 회색조 64x16 배열|None,  reader.title_diff(ref, image) -> 평균 절대 차이(0~1)|None(모름)
                                P5가 '제목이 사라졌다'는 화면 근거로 쓴다(OCR이 빈 문자열로 읽는 것만으로는 사라진 것으로 세지 않는다)

메뉴 칸 강조: 메뉴 칸은 노란 테두리·글자라 행용 highlight(청록 HSV)가 아니라 카드의 menu_highlight(노란 HSV, min_frac)를 쓴다.
menu는 그 상태 칸 사각형(entries[state].rect)의 노란 화소 비율·중심 y를 칸 글자와 함께 돌려준다. runtime/load_save.py의 menu_cell_ok는
비율이 None이거나 min_frac 미만, 중심 y가 point.y·칸 사각형 중심과 entry_y_tol 안으로 안 맞음, 이웃 칸도 노란색이면 칸을 확인하지
못한 것으로 본다(알 수 없는 상태의 칸은 ('', None, None)).

OCR 객체는 주입한다: read(image) -> str, read_words(image, psm=6) -> list[Word]. 느린 스레드에서만 부른다(OCR이 하위 프로세스다).
"""
from __future__ import annotations

import re
from typing import Any, Callable, Optional

from agent.perception import save_list
from agent.perception.ocr import fuzzy
from agent.runtime.load_save import LoadSaveRequest, LoadSaveResult, image_wh, frame_size_ok

_NO_COUNTS = {'mouse_left': 0, 'down': 0, 'point': 0, 'move': 0, 'escape': 0}


ROW_RECHECK_PSM = 11


class SaveListReader:
    """카드 save_load 절(spec)과 OCR로 화면을 읽는다. spec은 읽기만 한다."""

    def __init__(self, spec: dict, ocr: Any) -> None:
        self._spec = spec
        self._ocr = ocr

    def _menu_stats(self, image, state: str, entry: dict) -> tuple[float, Optional[float]]:
        """(칸 사각형 안 노란 비율, 노란 화소의 세로 중심 y). 비율은 칸 rect 기준이지만 중심 y는 rect를 위아래로 한 칸 간격
        (point와 neighbor_rects 중심 사이의 최대 거리)만큼 넓힌 영역에서 잰다: rect 안 화소만 보면 반 칸 밀린 강조의 중심도
        rect 안에 갇혀 어긋남이 작아 보인다."""
        mh = self._spec['menu_highlight']
        x0, y0, x1, y1 = entry['rect']
        py = float(entry['point'][1])
        rects = (self._spec.get('neighbor_rects') or {}).get(state) or []
        span = max((abs((r[1] + r[3]) / 2 - py) for r in rects), default=0.0)
        frac, _ = save_list.hsv_stats(image, entry['rect'], mh['hsv_lo'], mh['hsv_hi'])
        _, cy = save_list.hsv_stats(image, [x0, y0 - span, x1, y1 + span], mh['hsv_lo'], mh['hsv_hi'])
        return frac, cy

    def menu(self, image, state: str) -> tuple[str, Optional[float], Optional[float]]:
        """(칸 글자, 칸 사각형 안 노란 비율, 노란 화소의 세로 중심 y). 중심 y는 칸을 위아래로 한 칸 간격 넓힌 영역에서 잰다.
        노란 화소가 없으면 y는 None, 알 수 없는 상태는 ('', None, None)."""
        entry = (self._spec.get('entries') or {}).get(state)
        if not entry:
            return '', None, None
        text = save_list.title_text(image, entry['rect'], self._ocr)
        frac, cy = self._menu_stats(image, state, entry)
        return text, frac, cy

    def menu_neighbors(self, image, state: str) -> Optional[float]:
        """이웃 칸 사각형(카드 neighbor_rects[state])들의 노란 비율 최댓값. 사각형이 없으면 못 잰 것이라 None."""
        rects = (self._spec.get('neighbor_rects') or {}).get(state)
        if not rects:
            return None
        mh = self._spec['menu_highlight']
        return max(save_list.hsv_frac(image, r, mh['hsv_lo'], mh['hsv_hi']) for r in rects)

    def menu_light(self, image, state: str) -> tuple[Optional[float], Optional[float], Optional[float]]:
        """클릭 직전 재확인용(OCR 없음): (칸 노란 비율, 노란 중심 y, 이웃 칸 노란 비율). 알 수 없는 상태는 (None, None, None)."""
        entry = (self._spec.get('entries') or {}).get(state)
        if not entry:
            return None, None, None
        frac, cy = self._menu_stats(image, state, entry)
        return frac, cy, self.menu_neighbors(image, state)

    def title(self, image) -> str:
        return save_list.title_text(image, self._spec['title']['rect'], self._ocr)

    def _hl_spec(self) -> dict:
        return {**self._spec['list'], **(self._spec.get('highlight') or {})}      # rect·row_h는 list, hsv·min_frac·margin·y_offset은 highlight

    def rows(self, image) -> tuple[list, Optional[Any]]:
        lst = self._spec['list']
        part = save_list.crop(image, lst['rect'])
        if part.size == 0:
            return [], None
        words = self._ocr.read_words(part)
        rows = save_list.parse_rows(words, lst['rect'], image.shape, self._spec['name_pattern'],
                                    self._spec['time_regex'])
        return rows, save_list.highlighted_row(image, rows, self._hl_spec())

    def row_light(self, image, y: float) -> bool:
        """클릭 직전 재확인용(OCR 없음): 줄 y의 띠만 강조됐는가(다른 모든 줄과 margin 이상 벌어질 때만 참)."""
        return save_list.highlighted_target(image, float(y), self._hl_spec())

    def row_strip(self, image, y: float):
        """줄 y의 띠를 회색조 64x16으로 줄인 배열(없으면 None). P4 확정 프레임의 것을 보관했다가 클릭 직전 프레임과 비교한다."""
        return save_list.row_strip(image, self._hl_spec(), float(y))

    def row_diff(self, strip, image, y: float) -> float:
        """보관한 띠와 지금 image의 줄 y 띠의 평균 절대 화소 차이(0~1). 어느 쪽이든 없으면 1.0."""
        return save_list.strip_diff(strip, self.row_strip(image, y))

    def row_neighbor_min(self, image, y: float) -> Optional[float]:
        """P4 확정 프레임에서 줄 y의 띠가 위·아래 이웃 띠와 다른 정도의 최솟값(자기 보정). 못 재면 None."""
        return save_list.strip_neighbor_min(image, self._hl_spec(), float(y))

    def row_recheck(self, image, y: float, name: str, when) -> tuple:
        """클릭 직전 재확인: 줄 y의 띠만 잘라 OCR(read_words)로 다시 읽어 (ok, 정보). y는 실제 커서 y다(P4 확정 행의 y가 아니다).

        ok는 그 줄에서 읽은 행이 요청 이름과 정확히 같고(fuzzy 금지) 시각이 분까지 같고 min(name_conf, time_conf)가 카드 min_conf 이상일 때만
        참이다. 정보 dict: 참이면 읽은 행 {'name','when','conf','y'}, 거짓이면 {'why': 'row_text_mismatch'|'row_recheck_failed', 'detail', ...}.
        글자를 하나도 못 읽었거나(빈 결과) 띠가 비면 'row_recheck_failed', 읽었지만 요청과 다르면 'row_text_mismatch'다.
        띠는 줄 y ± row_h/2(목록 가로폭)라 이웃 줄(row_h 떨어짐)의 글자는 들어오지 않는다. 읽은 행의 y가 요청 y에서 2*y_tol 넘게
        벗어나면 그 행은 그 줄이 아니다(반 줄 밀림)."""
        lst = self._spec['list']
        half = float(lst['row_h']) / 2
        rect = [lst['rect'][0], float(y) - half, lst['rect'][2], float(y) + half]
        part = save_list.crop(image, rect)
        if part.size == 0:
            return False, {'why': 'row_recheck_failed', 'detail': 'empty_crop'}
        # psm 11(sparse text): 오프라인 재생(세션 20261204-000857 프레임 11장, 대상 AutoSave-7)에서 한 줄 띠를 psm 6은 3/11, psm 7은 1/11,
        # psm 11은 10/11 읽었다(이웃 이름·시각을 요구한 거짓 일치는 모두 0). 실게임에서 다시 잰다.
        words = self._ocr.read_words(part, psm=ROW_RECHECK_PSM)
        if not words:
            return False, {'why': 'row_recheck_failed', 'detail': 'no_words'}
        rows = save_list.parse_rows(words, rect, image.shape, self._spec['name_pattern'], self._spec['time_regex'])
        tol = 2 * float(self._spec.get('y_tol', 0.006))
        near = [r for r in rows if abs(r.y - float(y)) <= tol]
        read = [{'name': r.name, 'when': list(r.when) if r.when is not None else None,
                 'conf': min(r.name_conf, r.time_conf), 'y': r.y} for r in near]
        kind, row = save_list.find_save(near, name, tuple(when), float(self._spec.get('min_conf', 80)))
        if kind == 'unique':
            return True, read[near.index(row)]
        return False, {'why': 'row_text_mismatch', 'detail': kind, 'read': read}

    def title_strip(self, image):
        """제목 영역(카드 title.rect)을 회색조 64x16으로 줄인 배열(없으면 None). load_list 확정 프레임의 것을 보관한다."""
        return save_list.rect_strip(image, self._spec['title']['rect'])

    def title_diff(self, ref, image) -> Optional[float]:
        """보관한 제목 영역과 지금 image의 제목 영역의 평균 절대 화소 차이(0~1). 어느 쪽이든 없으면 None(모름, 1.0이 아니다)."""
        now = self.title_strip(image)
        if ref is None or now is None:
            return None
        return save_list.strip_diff(ref, now)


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
    카드에 frame_size가 있고 프레임 크기가 그 tol을 넘게 다르면 frame_size_mismatch(실제 실행과 같은 판정). 시작 상태가 허용 밖이면 start_state_not_allowed, 시간(p0+p1) 안에 못 정하면 start_state_unstable(프레임이 없거나 낡았으면 frame_stale).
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
        fs = spec.get('frame_size')                              # 카드가 기준 크기를 가졌으면 다른 해상도에서는 시작하지 않는다
        if fs is not None and not frame_size_ok(image_wh(frame.image), fs):
            result = ('failed', 'frame_size_mismatch', 'p0')
            break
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
        text, _hl, _hl_y = reader.menu(frame.image, seen)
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
