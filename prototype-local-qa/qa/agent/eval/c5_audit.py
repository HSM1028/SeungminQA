"""Objective C5 ("새 게임 적용 비용 & 코어 오염도") static analyzer CLI and library.

Measures:
1. Codebase split under ``qa/agent/``: ``core`` vs ``legacy_mission_bloat``
   (``mission_*.py``, ``route_*.py``, ``threat_*.py``) vs ``v2_generic``
   (generic v2 architecture modules) vs ``tests``.
2. Per-game application cost under ``qa/games/``: ``gamecard.json`` line count,
   template count, ``verified`` flag, ``probe_enabled`` status, and ``plugins`` list.
3. Static core leakage check verifying that v2 generic core modules contain zero
   hardcoded game-specific identifiers.

CLI usage (from ``qa/``):
  python -m agent.eval.c5_audit [--qa-dir PATH] [--json] [--out FILE] [--fail-on-leak]
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import io
import json
import re
import sys
import tokenize
import warnings
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

LEGACY_BLOAT_PATTERNS: tuple[str, ...] = (
    'mission_*.py',
    'route_*.py',
    'threat_*.py',
)

V2_GENERIC_FILES: tuple[str, ...] = (
    'plugins.py',
    'world/topo_nav.py',
    'runtime/topo_leaves.py',
    'control/servo.py',
    'runtime/servo_leaves.py',
    'runtime/suite.py',
    'slm/subgoal_v4.py',
    'world/subgoal_memory.py',
    'runtime/subgoal_leaves.py',
)
_V2_GENERIC_SET = frozenset(V2_GENERIC_FILES)

DEFAULT_FORBIDDEN_TERMS: tuple[str, ...] = (
    'cyberpunk',
    'night city',
    'placide',
    'dying_night',
    'nehan',
    'flatlined',
    'l4d2',
    'unload',
    'stardew',
    'gta5',
)

_NON_CODE_TOKENS = frozenset({
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.ENCODING,
    tokenize.ENDMARKER,
    tokenize.INDENT,
    tokenize.DEDENT,
})


def _docstring_spans(source: str) -> set[tuple[int, int]]:
    """Return ``(start_line, end_line)`` spans for standalone string literal statements."""
    spans: set[tuple[int, int]] = set()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', SyntaxWarning)
            warnings.simplefilter('ignore', DeprecationWarning)
            tree = ast.parse(source)
    except SyntaxError:
        return spans
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
            and hasattr(node, 'lineno')
            and hasattr(node, 'end_lineno')
            and node.end_lineno is not None
        ):
            spans.add((node.lineno, node.end_lineno))
    return spans


def _fallback_sloc(text: str, *, strip_hash_comments: bool) -> int:
    count = 0
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if strip_hash_comments and s.startswith('#'):
            continue
        count += 1
    return count


def count_sloc(path: Path) -> int:
    """Count non-empty, non-comment source lines accurately.

    For ``.py`` files, uses ``tokenize`` plus ``ast`` so inline comments keep
    their code line, ``#`` inside string literals is not misclassified as a
    comment, and standalone docstring statements are excluded from SLOC.
    For non-Python files (such as JSON), counts non-empty lines.
    """
    p = Path(path)
    text = p.read_text(encoding='utf-8', errors='replace')
    if not text:
        return 0
    if p.suffix.lower() != '.py':
        return _fallback_sloc(text, strip_hash_comments=False)

    doc_spans = _docstring_spans(text)
    raw_lines = text.splitlines()
    code_lines: set[int] = set()
    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        for tok in tokens:
            if tok.type in _NON_CODE_TOKENS:
                continue
            start_line = tok.start[0]
            end_line = tok.end[0]
            if tok.type == tokenize.STRING and (start_line, end_line) in doc_spans:
                continue
            for ln in range(start_line, end_line + 1):
                if 1 <= ln <= len(raw_lines) and raw_lines[ln - 1].strip():
                    code_lines.add(ln)
    except (tokenize.TokenError, IndentationError):
        return _fallback_sloc(text, strip_hash_comments=True)
    return len(code_lines)


def _count_total_lines(path: Path) -> int:
    text = Path(path).read_text(encoding='utf-8', errors='replace')
    return len(text.splitlines())


_WORD_BOUNDARY_TERMS = frozenset({'unload'})


def check_core_leakage(
    files: Iterable[Path],
    forbidden_terms: Optional[Sequence[str]] = None,
) -> list[dict[str, Any]]:
    """Scan ``files`` for hardcoded game-specific identifiers (case-insensitive).

    Returns a list of hit dicts ``{'file', 'line', 'term', 'text'}``.
    An empty list means zero leakage.
    """
    terms = tuple(DEFAULT_FORBIDDEN_TERMS if forbidden_terms is None else forbidden_terms)
    matchers: list[tuple[str, Any]] = []
    for t in terms:
        if not t:
            continue
        low = t.lower()
        if low in _WORD_BOUNDARY_TERMS:
            matchers.append((t, re.compile(rf'(?<![a-z0-9_]){re.escape(low)}(?![a-z0-9_])')))
        else:
            matchers.append((t, low))
    hits: list[dict[str, Any]] = []
    for raw_path in files:
        p = Path(raw_path)
        if not p.is_file():
            continue
        text = p.read_text(encoding='utf-8', errors='replace')
        for lineno, line in enumerate(text.splitlines(), start=1):
            line_low = line.lower()
            for orig, matcher in matchers:
                matched = bool(matcher.search(line_low)) if isinstance(matcher, re.Pattern) else (matcher in line_low)
                if matched:
                    hits.append({
                        'file': str(p),
                        'line': lineno,
                        'term': orig,
                        'text': line.strip()[:160],
                    })
    return hits


def _classify_agent_file(rel_posix: str, name: str) -> str:
    if rel_posix.startswith('tests/'):
        return 'tests'
    if rel_posix in _V2_GENERIC_SET:
        return 'v2_generic'
    for pat in LEGACY_BLOAT_PATTERNS:
        if fnmatch.fnmatch(name, pat):
            return 'legacy_mission_bloat'
    return 'core'


def _empty_bucket() -> dict[str, Any]:
    return {'files': 0, 'sloc': 0, 'total_lines': 0, 'paths': []}


def _audit_games(games_dir: Path) -> list[dict[str, Any]]:
    if not games_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for child in sorted(games_dir.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        card_path = child / 'gamecard.json'
        if not card_path.is_file():
            continue
        templates_dir = child / 'templates'
        template_count = (
            sum(1 for f in templates_dir.rglob('*') if f.is_file())
            if templates_dir.is_dir()
            else 0
        )
        total_lines = _count_total_lines(card_path)
        sloc = count_sloc(card_path)
        parse_error: Optional[str] = None
        data: dict[str, Any] = {}
        try:
            raw = json.loads(card_path.read_text(encoding='utf-8'))
            if isinstance(raw, dict):
                data = raw
            else:
                parse_error = 'gamecard root is not a JSON object'
        except (OSError, ValueError) as exc:
            parse_error = str(exc)

        rules = data.get('rules') if isinstance(data.get('rules'), dict) else {}
        probe = rules.get('probe') if isinstance(rules.get('probe'), dict) else {}
        allowed = probe.get('allowed')
        probe_enabled = isinstance(allowed, list) and len(allowed) > 0
        raw_plugins = data.get('plugins')
        plugins = list(raw_plugins) if isinstance(raw_plugins, list) else []

        out.append({
            'game': str(data.get('game') or child.name),
            'dir': child.name,
            'gamecard_lines': total_lines,
            'gamecard_sloc': sloc,
            'template_files': template_count,
            'verified': bool(data.get('verified', False)),
            'probe_enabled': probe_enabled,
            'plugins': plugins,
            'parse_error': parse_error,
        })
    return out


def audit_agent_tree(
    qa_dir: Path,
    forbidden_terms: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Audit ``qa/agent/`` and ``qa/games/`` for C5 cost & coupling metrics."""
    root = Path(qa_dir).resolve()
    agent_dir = root / 'agent'
    games_dir = root / 'games'

    buckets: dict[str, dict[str, Any]] = {
        'core': _empty_bucket(),
        'legacy_mission_bloat': _empty_bucket(),
        'v2_generic': _empty_bucket(),
        'tests': _empty_bucket(),
    }

    v2_existing_paths: list[Path] = []
    if agent_dir.is_dir():
        py_files = sorted(
            (
                p for p in agent_dir.rglob('*.py')
                if p.is_file() and '__pycache__' not in p.parts
            ),
            key=lambda p: p.relative_to(agent_dir).as_posix(),
        )
        for p in py_files:
            rel_posix = p.relative_to(agent_dir).as_posix()
            bucket_name = _classify_agent_file(rel_posix, p.name)
            b = buckets[bucket_name]
            b['files'] += 1
            b['sloc'] += count_sloc(p)
            b['total_lines'] += _count_total_lines(p)
            b['paths'].append(rel_posix)
            if bucket_name == 'v2_generic':
                v2_existing_paths.append(p)

    prod_files = (
        buckets['core']['files']
        + buckets['legacy_mission_bloat']['files']
        + buckets['v2_generic']['files']
    )
    prod_sloc = (
        buckets['core']['sloc']
        + buckets['legacy_mission_bloat']['sloc']
        + buckets['v2_generic']['sloc']
    )
    prod_total = (
        buckets['core']['total_lines']
        + buckets['legacy_mission_bloat']['total_lines']
        + buckets['v2_generic']['total_lines']
    )

    terms = tuple(DEFAULT_FORBIDDEN_TERMS if forbidden_terms is None else forbidden_terms)
    hits = check_core_leakage(v2_existing_paths, terms)
    # Normalize hit paths to relative posix paths when inside agent_dir
    norm_hits: list[dict[str, Any]] = []
    for h in hits:
        hp = Path(h['file'])
        try:
            rel = hp.relative_to(agent_dir).as_posix()
        except ValueError:
            rel = str(hp)
        norm_hits.append({**h, 'file': rel})

    games = _audit_games(games_dir)

    return {
        'qa_dir': str(root),
        'buckets': buckets,
        'summary': {
            'production_files': prod_files,
            'production_sloc': prod_sloc,
            'production_total_lines': prod_total,
            'legacy_bloat_ratio': (
                round(buckets['legacy_mission_bloat']['sloc'] / prod_sloc, 4)
                if prod_sloc > 0
                else 0.0
            ),
            'v2_generic_ratio': (
                round(buckets['v2_generic']['sloc'] / prod_sloc, 4)
                if prod_sloc > 0
                else 0.0
            ),
        },
        'games': games,
        'leakage': {
            'checked_files': [
                p.relative_to(agent_dir).as_posix() for p in v2_existing_paths
            ],
            'forbidden_terms': list(terms),
            'hits': norm_hits,
            'hit_count': len(norm_hits),
            'clean': len(norm_hits) == 0,
        },
    }


def format_markdown(report: dict[str, Any]) -> str:
    """Format an ``audit_agent_tree`` report into concise Markdown tables."""
    buckets = report.get('buckets', {})
    summary = report.get('summary', {})
    prod_sloc = int(summary.get('production_sloc', 0))

    def _pct(sloc: int) -> str:
        if prod_sloc <= 0:
            return '0.0%'
        return f'{(100.0 * sloc / prod_sloc):.1f}%'

    lines: list[str] = [
        '# C5 Core-Diff & Coupling Audit',
        '',
        '## Agent Codebase Breakdown',
        '',
        '| Bucket | Files | SLOC | Total Lines | Prod SLOC Share |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for key in ('v2_generic', 'core', 'legacy_mission_bloat'):
        b = buckets.get(key, {})
        sloc = int(b.get('sloc', 0))
        lines.append(
            f"| `{key}` | {b.get('files', 0)} | {sloc} | {b.get('total_lines', 0)} | {_pct(sloc)} |"
        )
    lines.append(
        f"| **production_total** | **{summary.get('production_files', 0)}** "
        f"| **{prod_sloc}** | **{summary.get('production_total_lines', 0)}** | **100.0%** |"
    )
    t = buckets.get('tests', {})
    lines.append(
        f"| `tests` | {t.get('files', 0)} | {t.get('sloc', 0)} | {t.get('total_lines', 0)} | - |"
    )

    leak = report.get('leakage', {})
    checked = leak.get('checked_files', [])
    hit_count = int(leak.get('hit_count', 0))
    status = 'CLEAN (0 hits)' if leak.get('clean', False) else f'LEAKAGE DETECTED ({hit_count} hits)'
    lines.extend([
        '',
        '## V2 Generic Core Leakage Check',
        '',
        f'- Status: **{status}**',
        f'- Checked files ({len(checked)}): '
        + (', '.join(f'`{f}`' for f in checked) if checked else '_none found_'),
    ])
    if hit_count > 0:
        lines.extend([
            '',
            '| File | Line | Term | Snippet |',
            '| --- | ---: | --- | --- |',
        ])
        for h in leak.get('hits', []):
            snippet = str(h.get('text', '')).replace('|', '\\|')
            lines.append(f"| `{h['file']}` | {h['line']} | `{h['term']}` | `{snippet}` |")

    games = report.get('games', [])
    lines.extend([
        '',
        '## Per-Game Application Cost',
        '',
        '| Game | Card Lines | Templates | Verified | Probe | Plugins |',
        '| --- | ---: | ---: | --- | --- | --- |',
    ])
    for g in games:
        plugins = g.get('plugins') or []
        plugins_str = ', '.join(str(p) for p in plugins) if plugins else '-'
        lines.append(
            f"| `{g['game']}` | {g['gamecard_lines']} | {g['template_files']} "
            f"| {'yes' if g['verified'] else 'no'} "
            f"| {'yes' if g['probe_enabled'] else 'no'} "
            f"| {plugins_str} |"
        )
    if not games:
        lines.append('| _none_ | 0 | 0 | - | - | - |')

    return '\n'.join(lines) + '\n'


def main(argv: Optional[Sequence[str]] = None) -> int:
    default_qa = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        prog='python -m agent.eval.c5_audit',
        description='Objective C5 core-diff, coupling, and game-card cost auditor.',
    )
    parser.add_argument(
        '--qa-dir',
        type=Path,
        default=default_qa,
        help='Path to qa/ directory containing agent/ and games/ (default: auto-detected).',
    )
    parser.add_argument(
        '--json',
        action='store_true',
        dest='as_json',
        help='Print full JSON report to stdout instead of Markdown.',
    )
    parser.add_argument(
        '--out',
        type=Path,
        default=None,
        help='Optional path to write JSON report.',
    )
    parser.add_argument(
        '--fail-on-leak',
        action='store_true',
        help='Exit with code 1 if any core leakage hit is found.',
    )
    args = parser.parse_args(argv)

    report = audit_agent_tree(args.qa_dir)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    if args.as_json:
        sys.stdout.write(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    else:
        sys.stdout.write(format_markdown(report))

    if args.fail_on_leak and not report['leakage']['clean']:
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
