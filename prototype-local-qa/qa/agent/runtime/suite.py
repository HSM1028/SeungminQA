"""다중 세이브포인트/시나리오 QA 스위트 실행기 및 집계기 (C1~C4).

세이브포인트별 격리 실행(한 세이브포인트의 크래시·끼임이 다음 세이브포인트 실행을 막지 않음),
C4 세이브포인트 커버리지, C2 고유 결함 시그니처/심각도 집계, C3 사람 리뷰 비용 지표를 산출하고
suite_summary.json 및 suite_report.md를 생성한다.
"""
from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

SEVERITIES = ('S1', 'S2', 'S3', 'S4')
_FATAL_STATUSES = frozenset({
    'crash', 'game_crash', 'fatal', 'error', 'exception', 'hung', 'stuck',
    'forbidden', 'aborted', 'abort', 'failed', 'timeout',
    'stopped', 'minimized', 'interrupted',
})
_FATAL_PREFIXES = ('error:', 'crash:', 'fatal:', 'exception:')


def _num(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return float(value) if math.isfinite(value) else default


def _opt_num(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _int_val(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return int(value)


def _normalize_severity(raw: Any) -> str:
    if isinstance(raw, str):
        up = raw.strip().upper()
        if up in SEVERITIES:
            return up
    return 'S4'


def incident_signature(incident: Mapping[str, Any]) -> str:
    """결함의 고유 시그니처 문자열. 명시적 signature 필드가 있으면 우선 사용한다."""
    sig = incident.get('signature')
    if isinstance(sig, str) and sig.strip():
        return sig.strip()
    kind = str(incident.get('kind') or 'unknown').strip() or 'unknown'
    severity = _normalize_severity(incident.get('severity'))
    detail = incident.get('detail') if isinstance(incident.get('detail'), Mapping) else {}
    state = incident.get('state') or detail.get('state') or ''
    state_str = str(state).strip()
    return f'{kind}|{severity}|{state_str}' if state_str else f'{kind}|{severity}'


@dataclass
class SavepointCase:
    """스위트 안의 단일 세이브포인트/시나리오 정의."""

    id: str
    label: str = ''
    seconds: float = 60.0
    driver: str = 'bt'
    probe: bool = True
    slm: bool = True
    pre_macro: list[dict[str, Any]] = field(default_factory=list)
    note: str = ''
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'SavepointCase':
        if not isinstance(data, Mapping):
            raise ValueError('SavepointCase는 dict여야 합니다')
        cid = str(data.get('id') or '').strip()
        if not cid:
            raise ValueError('SavepointCase.id는 비어 있지 않은 문자열이어야 합니다')
        pre_macro = data.get('pre_macro') or []
        if not isinstance(pre_macro, list):
            raise ValueError(f'SavepointCase({cid}).pre_macro는 목록이어야 합니다')
        tags = data.get('tags') or []
        if not isinstance(tags, list):
            raise ValueError(f'SavepointCase({cid}).tags는 목록이어야 합니다')
        return cls(
            id=cid,
            label=str(data.get('label') or ''),
            seconds=_num(data.get('seconds'), 60.0),
            driver=str(data.get('driver') or 'bt'),
            probe=bool(data.get('probe', True)),
            slm=bool(data.get('slm', True)),
            pre_macro=[dict(s) for s in pre_macro if isinstance(s, Mapping)],
            note=str(data.get('note') or ''),
            tags=[str(t) for t in tags],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            'id': self.id,
            'label': self.label,
            'seconds': self.seconds,
            'driver': self.driver,
            'probe': self.probe,
            'slm': self.slm,
            'pre_macro': list(self.pre_macro),
            'note': self.note,
            'tags': list(self.tags),
        }


@dataclass
class SuiteSpec:
    """다중 세이브포인트 QA 스위트 명세."""

    suite_name: str
    game: str
    savepoints: list[SavepointCase] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'SuiteSpec':
        if not isinstance(data, Mapping):
            raise ValueError('SuiteSpec은 dict여야 합니다')
        suite_name = str(data.get('suite_name') or '').strip()
        game = str(data.get('game') or '').strip()
        if not suite_name:
            raise ValueError('SuiteSpec.suite_name은 비어 있지 않은 문자열이어야 합니다')
        if not game:
            raise ValueError('SuiteSpec.game은 비어 있지 않은 문자열이어야 합니다')
        raw_sps = data.get('savepoints')
        if not isinstance(raw_sps, list):
            raise ValueError('SuiteSpec.savepoints는 목록이어야 합니다')
        savepoints = [
            sp if isinstance(sp, SavepointCase) else SavepointCase.from_dict(sp)
            for sp in raw_sps
        ]
        return cls(suite_name=suite_name, game=game, savepoints=savepoints)

    @classmethod
    def load(cls, path: Union[str, Path]) -> 'SuiteSpec':
        p = Path(path)
        data = json.loads(p.read_text(encoding='utf-8'))
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            'suite_name': self.suite_name,
            'game': self.game,
            'savepoints': [sp.to_dict() for sp in self.savepoints],
        }


def compute_c3_metrics(reviews: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """C3 사람 리뷰 비용 및 정밀도 지표를 계산한다.

    각 리뷰 항목: {'incident_id': str, 'verdict': 'tp'|'fp'|'unsure', 'review_s': float}.
    0 나누기를 피하고 계산 불가 지표는 None으로 돌려준다.
    """
    tp = 0
    fp = 0
    unsure = 0
    times: list[float] = []
    reviewed_count = 0

    for item in reviews:
        if not isinstance(item, Mapping):
            continue
        reviewed_count += 1
        verdict = str(item.get('verdict') or '').strip().lower()
        if verdict == 'tp':
            tp += 1
        elif verdict == 'fp':
            fp += 1
        elif verdict == 'unsure':
            unsure += 1
        rs = _opt_num(item.get('review_s'))
        if rs is not None and rs >= 0.0:
            times.append(rs)

    decided = tp + fp
    precision: Optional[float] = (tp / decided) if decided > 0 else None
    mean_review_s: Optional[float] = statistics.fmean(times) if times else None
    median_review_s: Optional[float] = statistics.median(times) if times else None
    est_min_per_10: Optional[float] = (
        (mean_review_s * 10.0) / 60.0 if mean_review_s is not None else None
    )

    return {
        'reviewed_count': reviewed_count,
        'tp': tp,
        'fp': fp,
        'unsure': unsure,
        'precision': precision,
        'mean_review_s': mean_review_s,
        'median_review_s': median_review_s,
        'estimated_minutes_per_10_incidents': est_min_per_10,
    }


@dataclass
class SuiteSummary:
    """스위트 전체 실행 요약 결과."""

    suite_name: str
    game: str
    total_savepoints: int
    completed_savepoints: int
    failed_savepoints: int
    coverage_ratio: float
    total_unattended_s: float
    operator_interventions: int
    forbidden_entries: int
    total_incidents: int
    unique_incident_signatures: list[str]
    severity_breakdown: dict[str, int]
    c3_metrics: dict[str, Any]
    savepoint_results: list[dict[str, Any]]
    incidents: list[dict[str, Any]]
    out_dir: str
    generated_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            'suite_name': self.suite_name,
            'game': self.game,
            'total_savepoints': self.total_savepoints,
            'completed_savepoints': self.completed_savepoints,
            'failed_savepoints': self.failed_savepoints,
            'coverage_ratio': self.coverage_ratio,
            'total_unattended_s': self.total_unattended_s,
            'operator_interventions': self.operator_interventions,
            'forbidden_entries': self.forbidden_entries,
            'total_incidents': self.total_incidents,
            'unique_incident_signatures': list(self.unique_incident_signatures),
            'severity_breakdown': dict(self.severity_breakdown),
            'c3_metrics': dict(self.c3_metrics),
            'savepoint_results': list(self.savepoint_results),
            'incidents': list(self.incidents),
            'out_dir': self.out_dir,
            'generated_utc': self.generated_utc,
        }


def _extract_unattended_s(res: Mapping[str, Any]) -> float:
    for key in ('unattended_s', 'total_unattended_s', 'duration_s', 'elapsed_s'):
        val = _opt_num(res.get(key))
        if val is not None:
            return max(0.0, val)
    metrics = res.get('metrics')
    if isinstance(metrics, Mapping):
        # Support both nested continuity dict and real continuity.summarize() layout (m1/span).
        m1 = metrics.get('m1')
        if isinstance(m1, Mapping):
            for key in ('max_s', 'median_s', 'total_s'):
                val = _opt_num(m1.get(key))
                if val is not None:
                    return max(0.0, val)
        span = metrics.get('span')
        if isinstance(span, Mapping):
            val = _opt_num(span.get('seconds'))
            if val is not None:
                return max(0.0, val)
        cont = metrics.get('continuity')
        if isinstance(cont, Mapping):
            for key in ('unattended_s', 'm1_unattended_s', 'longest_unattended_s'):
                val = _opt_num(cont.get(key))
                if val is not None:
                    return max(0.0, val)
    return 0.0


def _extract_int_metric(res: Mapping[str, Any], key: str) -> int:
    if key in res:
        return max(0, _int_val(res.get(key), 0))
    metrics = res.get('metrics')
    if isinstance(metrics, Mapping):
        # Real continuity.summarize() layout: metrics['safety'] = {'interventions': ..., 'forbidden': ...}
        safety = metrics.get('safety')
        if isinstance(safety, Mapping):
            alias = {
                'operator_interventions': ('interventions', 'operator_interventions'),
                'forbidden_entries': ('forbidden', 'forbidden_entries'),
            }.get(key, (key,))
            for ak in alias:
                if ak in safety:
                    return max(0, _int_val(safety.get(ak), 0))
        cont = metrics.get('continuity')
        if isinstance(cont, Mapping) and key in cont:
            return max(0, _int_val(cont.get(key), 0))
    return 0


def _determine_completed(res: Mapping[str, Any], status: str) -> bool:
    if 'completed' in res and isinstance(res['completed'], bool):
        return res['completed']
    if res.get('fatal') is True:
        return False
    low = status.strip().lower()
    if low in _FATAL_STATUSES or low.startswith(_FATAL_PREFIXES):
        return False
    if res.get('ok') is False:
        return False
    return True


def _coerce_spec(spec: Union[SuiteSpec, Mapping[str, Any], str, Path]) -> SuiteSpec:
    if isinstance(spec, SuiteSpec):
        return spec
    if isinstance(spec, (str, Path)):
        return SuiteSpec.load(spec)
    return SuiteSpec.from_dict(spec)


def _fmt_opt(val: Optional[float], fmt: str = '.2f', suffix: str = '') -> str:
    if val is None:
        return 'N/A'
    return f'{val:{fmt}}{suffix}'


def render_suite_report(summary: SuiteSummary) -> str:
    """C1, C2, C3, C4 지표를 담은 마크다운 리포트를 생성한다."""
    c3 = summary.c3_metrics
    sev = summary.severity_breakdown
    prec_str = f"{c3['precision'] * 100:.1f}%" if c3.get('precision') is not None else 'N/A'

    lines: list[str] = [
        f'# QA Suite Report: {summary.suite_name}',
        '',
        f'- **Game:** `{summary.game}`',
        f'- **Generated (UTC):** `{summary.generated_utc}`',
        f'- **Output Dir:** `{summary.out_dir}`',
        '',
        '## Summary Scorecard (C1–C4)',
        '',
        '| Pillar | Metric | Value |',
        '|---|---|---:|',
        f'| **C1** (Continuity & Safety) | Total Unattended Time | {summary.total_unattended_s:.1f} s |',
        f'| **C1** (Continuity & Safety) | Operator Interventions | {summary.operator_interventions} |',
        f'| **C1** (Continuity & Safety) | Forbidden State Entries | {summary.forbidden_entries} |',
        f'| **C2** (Incident Detection) | Total Incidents | {summary.total_incidents} |',
        f'| **C2** (Incident Detection) | Unique Incident Signatures | {len(summary.unique_incident_signatures)} |',
        f"| **C2** (Severity Breakdown) | S1 / S2 / S3 / S4 | {sev.get('S1', 0)} / {sev.get('S2', 0)} / {sev.get('S3', 0)} / {sev.get('S4', 0)} |",
        f"| **C3** (Human Review Cost) | Reviewed Incidents (TP / FP / Unsure) | {c3.get('reviewed_count', 0)} ({c3.get('tp', 0)} / {c3.get('fp', 0)} / {c3.get('unsure', 0)}) |",
        f'| **C3** (Human Review Cost) | Precision (`tp / (tp + fp)`) | {prec_str} |',
        f"| **C3** (Human Review Cost) | Mean / Median Review Time | {_fmt_opt(c3.get('mean_review_s'), '.2f', ' s')} / {_fmt_opt(c3.get('median_review_s'), '.2f', ' s')} |",
        f"| **C3** (Human Review Cost) | Est. Minutes per 10 Incidents | {_fmt_opt(c3.get('estimated_minutes_per_10_incidents'), '.2f', ' min')} |",
        f'| **C4** (Savepoint Coverage) | Savepoints Completed / Total | {summary.completed_savepoints} / {summary.total_savepoints} |',
        f'| **C4** (Savepoint Coverage) | Coverage Ratio | {summary.coverage_ratio * 100:.1f}% |',
        '',
        '## C4 Savepoint Breakdown',
        '',
        '| Savepoint ID | Label | Driver | Probe | SLM | Status | Completed | Unattended (s) | Incidents | Tags |',
        '|---|---|---|:-:|:-:|---|:-:|---:|---:|---|',
    ]

    for sp in summary.savepoint_results:
        tags = ', '.join(sp.get('tags') or []) or '-'
        comp = 'Yes' if sp.get('completed') else 'No'
        probe_flag = 'On' if sp.get('probe') else 'Off'
        slm_flag = 'On' if sp.get('slm') else 'Off'
        lines.append(
            f"| `{sp['id']}` | {sp.get('label') or '-'} | `{sp.get('driver')}` | "
            f"{probe_flag} | {slm_flag} | `{sp.get('status')}` | {comp} | "
            f"{_num(sp.get('unattended_s')):.1f} | {sp.get('incident_count', 0)} | {tags} |"
        )

    lines += ['', '## C2 Unique Incident Signatures', '']
    if not summary.unique_incident_signatures:
        lines.append('No incidents recorded.')
    else:
        sig_counts: dict[str, int] = {}
        for inc in summary.incidents:
            sig = inc.get('signature') or incident_signature(inc)
            sig_counts[sig] = sig_counts.get(sig, 0) + 1
        lines += ['| Signature | Count |', '|---|---:|']
        for sig in summary.unique_incident_signatures:
            lines.append(f'| `{sig}` | {sig_counts.get(sig, 0)} |')

    lines.append('')
    return '\n'.join(lines)


def run_suite(
    spec: Union[SuiteSpec, Mapping[str, Any], str, Path],
    runner_fn: Callable[[SavepointCase], Mapping[str, Any]],
    out_dir: Union[str, Path],
    *,
    reviews: Optional[Sequence[Mapping[str, Any]]] = None,
) -> SuiteSummary:
    """스위트의 모든 세이브포인트를 격리 실행하고 C1~C4 요약 및 리포트를 기록한다."""
    suite = _coerce_spec(spec)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    savepoint_results: list[dict[str, Any]] = []
    all_incidents: list[dict[str, Any]] = []
    all_reviews: list[Mapping[str, Any]] = list(reviews or [])
    severity_breakdown: dict[str, int] = {s: 0 for s in SEVERITIES}
    signatures: set[str] = set()

    completed_count = 0
    total_unattended_s = 0.0
    total_interventions = 0
    total_forbidden = 0

    for case in suite.savepoints:
        sp_incidents: list[dict[str, Any]] = []
        error_msg: Optional[str] = None
        unattended_s = 0.0
        interventions = 0
        forbidden = 0

        try:
            raw = runner_fn(case)
            res: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
            status = str(res.get('status') or res.get('end_reason') or 'done')
            completed = _determine_completed(res, status)
            unattended_s = _extract_unattended_s(res)
            interventions = _extract_int_metric(res, 'operator_interventions')
            forbidden = _extract_int_metric(res, 'forbidden_entries')
            if status.lower() == 'forbidden' and forbidden == 0:
                forbidden = 1

            raw_incs = res.get('incidents') or []
            if isinstance(raw_incs, list):
                for idx, item in enumerate(raw_incs):
                    inc: Optional[dict[str, Any]] = None
                    if isinstance(item, Mapping):
                        inc = dict(item)
                    elif isinstance(item, (str, Path)):
                        # Support real session.py summary['incidents'] which stores bundle dir/file paths.
                        p = Path(item)
                        meta_path = (p / 'incident.json') if p.is_dir() else p
                        if meta_path.is_file() and meta_path.suffix.lower() == '.json':
                            try:
                                loaded = json.loads(meta_path.read_text(encoding='utf-8'))
                                if isinstance(loaded, Mapping):
                                    inc = dict(loaded)
                                    inc.setdefault('bundle_path', str(p))
                            except (OSError, ValueError):
                                inc = None
                        if inc is None:
                            inc = {'kind': p.name or 'bundle', 'severity': 'S3', 'bundle_path': str(p)}
                    if inc is None:
                        continue
                    inc.setdefault('id', f'{case.id}-inc-{idx + 1}')
                    inc.setdefault('savepoint_id', case.id)
                    inc['severity'] = _normalize_severity(inc.get('severity'))
                    inc['signature'] = incident_signature(inc)
                    sp_incidents.append(inc)

            if not completed and not sp_incidents:
                synth_sev = 'S1' if status.lower() in {'crash', 'fatal', 'error', 'hung'} else 'S2'
                synth = {
                    'id': f'{case.id}-{status.lower()}',
                    'savepoint_id': case.id,
                    'kind': f'session_{status.lower()}',
                    'severity': synth_sev,
                    'detail': {'status': status, 'error': res.get('error')},
                }
                synth['signature'] = incident_signature(synth)
                sp_incidents.append(synth)

            if res.get('error'):
                error_msg = str(res.get('error'))

            case_reviews = res.get('reviews')
            if isinstance(case_reviews, list):
                all_reviews.extend(r for r in case_reviews if isinstance(r, Mapping))

        except Exception as exc:  # noqa: BLE001 — 세이브포인트 격리 실행
            status = 'crash'
            completed = False
            error_msg = f'{type(exc).__name__}: {exc}'
            crash_inc = {
                'id': f'{case.id}-crash',
                'savepoint_id': case.id,
                'kind': 'runner_crash',
                'severity': 'S1',
                'detail': {'exc_type': type(exc).__name__, 'error': str(exc)},
            }
            crash_inc['signature'] = incident_signature(crash_inc)
            sp_incidents.append(crash_inc)

        if completed:
            completed_count += 1
        total_unattended_s += unattended_s
        total_interventions += interventions
        total_forbidden += forbidden

        for inc in sp_incidents:
            severity_breakdown[_normalize_severity(inc.get('severity'))] += 1
            signatures.add(inc['signature'])
            all_incidents.append(inc)

        savepoint_results.append({
            'id': case.id,
            'label': case.label,
            'seconds': case.seconds,
            'driver': case.driver,
            'probe': case.probe,
            'slm': case.slm,
            'note': case.note,
            'tags': list(case.tags),
            'status': status,
            'completed': completed,
            'unattended_s': unattended_s,
            'operator_interventions': interventions,
            'forbidden_entries': forbidden,
            'incident_count': len(sp_incidents),
            'error': error_msg,
        })

    total_sp = len(suite.savepoints)
    coverage_ratio = (completed_count / total_sp) if total_sp > 0 else 0.0
    c3 = compute_c3_metrics(all_reviews)
    generated_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    summary = SuiteSummary(
        suite_name=suite.suite_name,
        game=suite.game,
        total_savepoints=total_sp,
        completed_savepoints=completed_count,
        failed_savepoints=total_sp - completed_count,
        coverage_ratio=coverage_ratio,
        total_unattended_s=total_unattended_s,
        operator_interventions=total_interventions,
        forbidden_entries=total_forbidden,
        total_incidents=len(all_incidents),
        unique_incident_signatures=sorted(signatures),
        severity_breakdown=severity_breakdown,
        c3_metrics=c3,
        savepoint_results=savepoint_results,
        incidents=all_incidents,
        out_dir=str(root),
        generated_utc=generated_utc,
    )

    (root / 'suite_summary.json').write_text(
        json.dumps(summary.to_dict(), ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    (root / 'suite_report.md').write_text(
        render_suite_report(summary),
        encoding='utf-8',
    )
    return summary
