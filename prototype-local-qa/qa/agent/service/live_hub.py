"""SeungminQA Live Hub: Loopback-only Standalone 1-Click Web UI + Streamable HTTP MCP.

Exposes two interfaces over the exact same game-agnostic backend on 127.0.0.1:
  1. Streamable HTTP MCP endpoint (``POST /mcp``) implementing JSON-RPC 2.0
     (``initialize``, ``notifications/initialized``, ``tools/list``, ``tools/call``)
     with a strict tool whitelist.
  2. Standalone 1-Click Local Web UI (``GET /``) + JSON REST API
     (``GET /api/status``, ``GET /api/games``, ``GET /api/sessions``,
      ``POST /api/launch``, ``POST /api/run``, ``POST /api/stop``,
      ``POST /api/pause``, ``POST /api/video``, ``GET /api/media``).

CLI usage:
  python -m agent.service.live_hub --port 18765 --sessions-root <dir>
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional, Sequence

from agent.report.video import render_session_video

DEFAULT_HOST = '127.0.0.1'
DEFAULT_PORT = 18765
LOOPBACK_HOSTS = frozenset({'127.0.0.1', 'localhost', '::1'})
MCP_PROTOCOL_VERSION = '2025-03-26'
SERVER_NAME = 'seungminqa-live-hub'
SERVER_VERSION = '1.0.0'

ALLOWED_MODES: tuple[str, ...] = (
    'dry_smoke',
    'topo_pure',
    'mission_v4',
    'mission_v3',
    'full_v3',
    'human_demo',
)

MODE_PRESETS: dict[str, dict[str, Any]] = {
    'dry_smoke': {
        'label': 'Dry Smoke (No Input)',
        'description': 'Capture + perception + BT smoke check without sending inputs.',
        'env': {
            'QA_SUBGOAL': '0',
            'QA_SERVO': '0',
        },
        'extra_cli': ['--dry-input', '--no-slm', '--no-probe', '--no-perf'],
    },
    'topo_pure': {
        'label': 'Topo Pure (Frontier Nav)',
        'description': 'Pure topological frontier exploration without task trees or SLM.',
        'env': {
            'QA_SUBGOAL': '0',
            'QA_SERVO': '0',
        },
        'extra_cli': ['--no-probe', '--no-task', '--no-slm'],
    },
    'mission_v4': {
        'label': 'Mission v4 (Visual Subgoal + Servo)',
        'description': 'arch-v4 Hierarchical Visual Subgoal Commitment with dedicated VLM advisor and threat servo.',
        'env': {
            'QA_SUBGOAL': '1',
            'QA_SERVO': '1',
            'QA_FLOOR_EXPLORE': '0',
        },
        'extra_cli': ['--no-probe'],
    },
    'mission_v3': {
        'label': 'Mission v4 (MCP Compat Alias)',
        'description': 'MCP-compatible alias running arch-v4 Hierarchical Visual Subgoal Commitment + Servo.',
        'env': {
            'QA_SUBGOAL': '1',
            'QA_SERVO': '1',
            'QA_FLOOR_EXPLORE': '0',
        },
        'extra_cli': ['--no-probe'],
    },
    'full_v3': {
        'label': 'Full v3 (WorldModel + Topo + Servo)',
        'description': 'Topological exploration + Servo (non-subgoal compatibility preset).',
        'env': {
            'QA_SUBGOAL': '0',
            'QA_SERVO': '1',
        },
        'extra_cli': ['--no-probe'],
    },
    'human_demo': {
        'label': 'Human Demo (Passive Recorder)',
        'description': 'Zero-interference passive recorder (10 Hz frames + 60 Hz keys + Raw Mouse dx/dy). Press F8 or Stop to finish.',
        'env': {},
        'extra_cli': ['--hz', '10', '--resize', '1280x720'],
        'module': 'agent.harness.human_recorder',
    },
}

WHITELISTED_TOOLS: tuple[str, ...] = (
    'game_status',
    'launch_game',
    'run_live_session',
    'job_status',
    'stop_session',
    'pause_game',
    'quicksave_game',
    'quickload_game',
    'render_video',
)

_ALLOWED_MEDIA_EXTS = frozenset({'.mp4', '.avi', '.jpg', '.jpeg', '.png', '.svg', '.html'})
_MAX_BODY_BYTES = 1_048_576


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_loopback(host: str) -> str:
    h = (host or '').strip()
    if h not in LOOPBACK_HOSTS:
        raise ValueError(f'Live Hub is loopback-only; refusing non-loopback host {host!r}')
    return h


def _list_running_processes() -> dict[str, list[int]]:
    """Return mapping ``process_name_lower -> [pid, ...]`` via stdlib subprocess."""
    procs: dict[str, list[int]] = {}
    if os.name == 'nt':
        try:
            cp = subprocess.run(
                ['tasklist', '/FO', 'CSV', '/NH'],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if cp.returncode == 0 and cp.stdout:
                reader = csv.reader(io.StringIO(cp.stdout))
                for row in reader:
                    if len(row) < 2:
                        continue
                    img = row[0].strip().lower()
                    pid_s = row[1].strip().replace(',', '')
                    if img and pid_s.isdigit():
                        procs.setdefault(img, []).append(int(pid_s))
        except Exception:
            pass
    else:
        try:
            cp = subprocess.run(
                ['ps', '-eo', 'pid=,comm='],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if cp.returncode == 0 and cp.stdout:
                for line in cp.stdout.splitlines():
                    parts = line.strip().split(None, 1)
                    if len(parts) == 2 and parts[0].isdigit():
                        procs.setdefault(parts[1].strip().lower(), []).append(int(parts[0]))
        except Exception:
            pass
    return procs


def _infer_launch_args(card_data: dict[str, Any]) -> list[str]:
    """Derive game-agnostic launch args from a gamecard's build/notes fields."""
    build = card_data.get('build') if isinstance(card_data.get('build'), dict) else {}
    raw_args = build.get('launch_args')
    if isinstance(raw_args, list):
        return [str(a) for a in raw_args if isinstance(a, (str, int, float)) and str(a).strip()]

    text_chunks: list[str] = []
    for key in ('launcher', 'note'):
        val = build.get(key)
        if isinstance(val, str):
            text_chunks.append(val)
    notes = card_data.get('notes')
    if isinstance(notes, list):
        for item in notes:
            if isinstance(item, str):
                text_chunks.append(item)
    joined = '\n'.join(text_chunks)
    if '--launcher-skip' in joined:
        return ['--launcher-skip']
    return []


def _extract_summary_metrics(summary_path: Path) -> Optional[dict[str, Any]]:
    if not summary_path.is_file():
        return None
    try:
        raw = json.loads(summary_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None

    metrics = raw.get('metrics') if isinstance(raw.get('metrics'), dict) else {}
    m1 = metrics.get('m1') if isinstance(metrics.get('m1'), dict) else {}
    m2 = metrics.get('m2') if isinstance(metrics.get('m2'), dict) else {}
    span = metrics.get('span') if isinstance(metrics.get('span'), dict) else {}
    agent_rep = raw.get('agent') if isinstance(raw.get('agent'), dict) else {}
    incidents = raw.get('incidents') if isinstance(raw.get('incidents'), list) else []

    return {
        'session': raw.get('session'),
        'game': raw.get('game'),
        'end_reason': raw.get('end_reason'),
        'events': raw.get('events'),
        'incidents_count': len(incidents),
        'span_seconds': span.get('seconds'),
        'm1_longest_s': m1.get('longest_s'),
        'm1_segments': m1.get('segments'),
        'm2_stall_ratio': m2.get('stall_ratio'),
        'bumps': agent_rep.get('bumps'),
        'notes': raw.get('notes', [])[:5] if isinstance(raw.get('notes'), list) else [],
    }


def _find_rendered_video(session_dir: Path) -> Optional[Path]:
    candidates = (
        session_dir / 'report' / 'session_overlay.mp4',
        session_dir / 'report' / 'session_overlay.avi',
        session_dir / 'report' / 'session_raw.mp4',
        session_dir / 'report' / 'session_raw.avi',
        session_dir / 'session_overlay.mp4',
    )
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    report_dir = session_dir / 'report'
    if report_dir.is_dir():
        for ext in ('*.mp4', '*.avi'):
            for found in sorted(report_dir.glob(ext), key=lambda p: p.stat().st_mtime, reverse=True):
                if found.stat().st_size > 0:
                    return found
    return None


class LiveHubController:
    """Thread-safe game-agnostic backend shared by MCP and Standalone Web UI."""

    def __init__(
        self,
        qa_dir: Path,
        sessions_root: Path,
        python_exe: Optional[str] = None,
        heavy_lock_paths: Optional[Sequence[Path]] = None,
    ) -> None:
        self.qa_dir = Path(qa_dir).resolve()
        self.games_dir = self.qa_dir / 'games'
        self.sessions_root = Path(sessions_root).resolve()
        self.python_exe = str(python_exe or sys.executable)
        if heavy_lock_paths is not None:
            self._heavy_lock_paths = [Path(p) for p in heavy_lock_paths]
        else:
            cands = [
                self.sessions_root.parent / 'heavy.lock',
                self.qa_dir.parent / 'artifacts' / 'heavy.lock',
            ]
            seen: set[str] = set()
            uniq: list[Path] = []
            for p in cands:
                key = str(p.resolve()).lower()
                if key not in seen:
                    seen.add(key)
                    uniq.append(p)
            self._heavy_lock_paths = uniq

        self._lock = threading.Lock()
        self._active_proc: Optional[subprocess.Popen[str]] = None
        self._active_thread: Optional[threading.Thread] = None
        self._job: Optional[dict[str, Any]] = None
        self._log_tail: deque[str] = deque(maxlen=200)

    # ------------------------------------------------------------------ Discovery

    def discover_games(self, running_procs: Optional[dict[str, list[int]]] = None) -> list[dict[str, Any]]:
        procs = running_procs if running_procs is not None else _list_running_processes()
        out: list[dict[str, Any]] = []
        if not self.games_dir.is_dir():
            return out

        for child in sorted(self.games_dir.iterdir(), key=lambda p: p.name):
            if not child.is_dir():
                continue
            card_path = child / 'gamecard.json'
            if not card_path.is_file():
                continue
            try:
                data = json.loads(card_path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue

            game_id = str(data.get('game') or child.name)
            build = data.get('build') if isinstance(data.get('build'), dict) else {}
            exe = build.get('executable')
            exe_str = str(exe) if isinstance(exe, str) and exe.strip() else None
            proc_name = build.get('process')
            proc_str = str(proc_name) if isinstance(proc_name, str) and proc_name.strip() else None
            pids = procs.get(proc_str.lower(), []) if proc_str else []

            out.append({
                'game': game_id,
                'dir': child.name,
                'title': str(data.get('title') or game_id),
                'verified': bool(data.get('verified', False)),
                'process': proc_str,
                'window_title': build.get('window_title'),
                'executable': exe_str,
                'executable_exists': bool(exe_str and Path(exe_str).is_file()),
                'launch_args': _infer_launch_args(data),
                'running': len(pids) > 0,
                'pids': pids,
                'card_path': str(card_path),
            })
        return out

    def _get_game_card(self, game: str) -> tuple[dict[str, Any], dict[str, Any]]:
        game_key = str(game or '').strip()
        if not game_key:
            raise ValueError('game parameter is required')
        for info in self.discover_games(running_procs={}):
            if info['game'] == game_key or info['dir'] == game_key:
                raw = json.loads(Path(info['card_path']).read_text(encoding='utf-8'))
                return info, raw
        raise ValueError(f'Unknown game: {game_key!r}')

    def check_heavy_lock(self) -> dict[str, Any]:
        for path in self._heavy_lock_paths:
            if path.is_file():
                try:
                    content = path.read_text(encoding='utf-8', errors='replace').strip()
                except OSError as exc:
                    content = f'<unreadable: {exc}>'
                return {'exists': True, 'path': str(path), 'content': content}
        default_path = str(self._heavy_lock_paths[0]) if self._heavy_lock_paths else None
        return {'exists': False, 'path': default_path, 'content': None}

    # ------------------------------------------------------------------ Job helpers

    def _job_snapshot_locked(self) -> dict[str, Any]:
        if self._job is None:
            return {'state': 'idle', 'active': False}
        snap = dict(self._job)
        started_mono = snap.pop('_started_mono', None)
        ended_mono = snap.pop('_ended_mono', None)
        if started_mono is not None:
            ref = ended_mono if ended_mono is not None else time.monotonic()
            snap['elapsed_s'] = round(max(0.0, ref - started_mono), 2)
        snap['active'] = snap.get('state') == 'running'
        snap['log_tail'] = list(self._log_tail)[-50:]
        return snap

    def job_status(self) -> dict[str, Any]:
        with self._lock:
            return {'ok': True, 'job': self._job_snapshot_locked()}

    def _to_media_url(self, file_path: Path) -> Optional[str]:
        try:
            rel = file_path.resolve().relative_to(self.sessions_root.resolve())
        except ValueError:
            return None
        return '/api/media?path=' + urllib.parse.quote(rel.as_posix())

    def resolve_media_path(self, rel_path: str) -> Optional[Path]:
        if not rel_path:
            return None
        candidate = (self.sessions_root / rel_path).resolve()
        try:
            candidate.relative_to(self.sessions_root.resolve())
        except ValueError:
            return None
        if candidate.suffix.lower() not in _ALLOWED_MEDIA_EXTS:
            return None
        if not candidate.is_file():
            return None
        return candidate

    # ------------------------------------------------------------------ Core actions

    def game_status(self) -> dict[str, Any]:
        procs = _list_running_processes()
        games = self.discover_games(running_procs=procs)
        running_games = [
            {'game': g['game'], 'process': g['process'], 'pids': g['pids'], 'window_title': g['window_title']}
            for g in games
            if g['running']
        ]
        with self._lock:
            job = self._job_snapshot_locked()
        return {
            'ok': True,
            'timestamp_utc': _now_iso(),
            'qa_dir': str(self.qa_dir),
            'sessions_root': str(self.sessions_root),
            'heavy_lock': self.check_heavy_lock(),
            'running_games': running_games,
            'games': games,
            'modes': [
                {
                    'id': m,
                    'label': MODE_PRESETS[m]['label'],
                    'description': MODE_PRESETS[m]['description'],
                    'env': dict(MODE_PRESETS[m]['env']),
                }
                for m in ALLOWED_MODES
            ],
            'job': job,
        }

    def launch_game(self, game: str, extra_args: Optional[Sequence[str]] = None) -> dict[str, Any]:
        info, card_data = self._get_game_card(game)
        exe = info.get('executable')
        if not exe:
            return {'ok': False, 'game': info['game'], 'error': 'gamecard build.executable is not configured'}
        exe_path = Path(exe)
        if not exe_path.is_file():
            return {'ok': False, 'game': info['game'], 'error': f'executable not found: {exe}'}

        procs = _list_running_processes()
        proc_name = info.get('process')
        if proc_name and procs.get(proc_name.lower()):
            return {
                'ok': True,
                'game': info['game'],
                'already_running': True,
                'pids': procs[proc_name.lower()],
                'executable': str(exe_path),
            }

        args = _infer_launch_args(card_data)
        if extra_args:
            args.extend(str(a) for a in extra_args if str(a).strip())

        popen_kwargs: dict[str, Any] = {
            'cwd': str(exe_path.parent),
            'stdin': subprocess.DEVNULL,
            'stdout': subprocess.DEVNULL,
            'stderr': subprocess.DEVNULL,
        }
        if os.name == 'nt':
            popen_kwargs['creationflags'] = (
                getattr(subprocess, 'DETACHED_PROCESS', 0x00000008)
                | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0x00000200)
            )
        try:
            proc = subprocess.Popen([str(exe_path), *args], **popen_kwargs)
        except OSError as exc:
            return {'ok': False, 'game': info['game'], 'error': f'failed to launch executable: {exc}'}

        return {
            'ok': True,
            'game': info['game'],
            'already_running': False,
            'pid': proc.pid,
            'executable': str(exe_path),
            'args': args,
        }

    def run_live_session(
        self,
        game: str,
        mode: str = 'mission_v3',
        seconds: float = 60.0,
        launch_game: bool = False,
        wait: bool = False,
        dino_topo: Optional[bool] = None,
        latent_wm: Optional[bool] = None,
    ) -> dict[str, Any]:
        info, _card_data = self._get_game_card(game)
        mode_key = str(mode or 'mission_v3').strip()
        if mode_key not in MODE_PRESETS:
            raise ValueError(f'Unsupported mode {mode_key!r}; expected one of {list(ALLOWED_MODES)}')
        try:
            sec_val = float(seconds)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Invalid seconds value: {seconds!r}') from exc
        if sec_val <= 0 or sec_val > 86400:
            raise ValueError(f'seconds must be between 1 and 86400, got {sec_val}')

        with self._lock:
            if self._job is not None and self._job.get('state') == 'running':
                return {
                    'ok': False,
                    'error': 'Another live QA session is already active; stop or wait for it first.',
                    'active_job': self._job_snapshot_locked(),
                }

        launch_info: Optional[dict[str, Any]] = None
        if launch_game:
            launch_info = self.launch_game(info['game'])
            if not launch_info.get('ok'):
                return {
                    'ok': False,
                    'error': f"Failed to launch game: {launch_info.get('error')}",
                    'launch': launch_info,
                }
            if not launch_info.get('already_running'):
                time.sleep(2.0)

        preset = MODE_PRESETS[mode_key]
        ts = datetime.now().strftime('%Y%m%d-%H%M%S')
        dir_tag = 'mission_v4' if preset['env'].get('QA_SUBGOAL') == '1' else mode_key
        base_out = self.sessions_root / info['game'] / f'sqa-hub-{dir_tag}-{ts}'
        out_dir = base_out
        suffix = 1
        while out_dir.exists():
            out_dir = self.sessions_root / info['game'] / f'sqa-hub-{dir_tag}-{ts}-{suffix}'
            suffix += 1
        out_dir.mkdir(parents=True, exist_ok=True)

        env_flags = dict(preset['env'])
        # Legacy dino_topo/latent_wm parameters kept for API compatibility; E2a panoramic memory lives under QA_SUBGOAL_TOPO_MEM.
        if dino_topo is not None:
            env_flags['QA_SUBGOAL_TOPO_MEM'] = '1' if dino_topo else '0'
        _ = latent_wm

        env = os.environ.copy()
        env['PYTHONPATH'] = str(self.qa_dir)
        env['PYTHONUNBUFFERED'] = '1'
        env['QA_GAME'] = str(info['game'])
        env.update(env_flags)

        if preset.get('module'):
            cmd = [
                self.python_exe,
                '-m',
                str(preset['module']),
                '--game',
                info['game'],
                '--seconds',
                str(sec_val),
                '--out',
                str(out_dir),
                *preset['extra_cli'],
            ]
        else:
            cmd = [
                self.python_exe,
                '-m',
                'agent',
                'run',
                '--game',
                info['game'],
                '--seconds',
                str(sec_val),
                '--out',
                str(out_dir),
                *preset['extra_cli'],
            ]

        job_id = uuid.uuid4().hex[:10]
        log_path = out_dir / 'hub_stdout.log'

        with self._lock:
            if self._job is not None and self._job.get('state') == 'running':
                return {
                    'ok': False,
                    'error': 'Another live QA session is already active; stop or wait for it first.',
                    'active_job': self._job_snapshot_locked(),
                }
            self._log_tail.clear()
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.qa_dir),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding='utf-8',
                    errors='replace',
                    bufsize=1,
                )
            except OSError as exc:
                return {'ok': False, 'error': f'Failed to spawn QA session subprocess: {exc}'}

            self._active_proc = proc
            self._job = {
                'job_id': job_id,
                'game': info['game'],
                'mode': mode_key,
                'seconds': sec_val,
                'state': 'running',
                'pid': proc.pid,
                'session_dir': str(out_dir),
                'log_path': str(log_path),
                'env': env_flags,
                'cmd': cmd,
                'started_utc': _now_iso(),
                'ended_utc': None,
                'exit_code': None,
                'stop_requested': False,
                'summary': None,
                'launch': launch_info,
                '_started_mono': time.monotonic(),
                '_ended_mono': None,
            }

            monitor = threading.Thread(
                target=self._monitor_job,
                args=(job_id, proc, out_dir, log_path),
                name=f'sqa-hub-job-{job_id}',
                daemon=True,
            )
            self._active_thread = monitor
            monitor.start()
            initial_snap = self._job_snapshot_locked()

        if wait:
            monitor.join(timeout=max(30.0, sec_val + 120.0))
            with self._lock:
                final_snap = self._job_snapshot_locked()
            return {'ok': final_snap.get('state') in ('completed', 'stopped'), 'job': final_snap}

        return {'ok': True, 'job': initial_snap}

    def _monitor_job(
        self,
        job_id: str,
        proc: subprocess.Popen[str],
        out_dir: Path,
        log_path: Path,
    ) -> None:
        try:
            with open(log_path, 'a', encoding='utf-8', errors='replace') as lf:
                if proc.stdout is not None:
                    for line in proc.stdout:
                        clean = line.rstrip('\r\n')
                        lf.write(clean + '\n')
                        lf.flush()
                        with self._lock:
                            if self._job and self._job.get('job_id') == job_id:
                                self._log_tail.append(clean)
        except Exception as exc:
            with self._lock:
                if self._job and self._job.get('job_id') == job_id:
                    self._log_tail.append(f'[hub-log-error] {exc}')
        finally:
            rc = proc.wait()
            summary = _extract_summary_metrics(out_dir / 'summary.json')
            scorecard_brief: Optional[dict[str, Any]] = None
            learning_brief: Optional[dict[str, Any]] = None
            game_name = ''
            mode_name = ''
            with self._lock:
                if self._job and self._job.get('job_id') == job_id:
                    game_name = str(self._job.get('game') or '')
                    mode_name = str(self._job.get('mode') or '')
            if mode_name != 'human_demo' and (out_dir / 'summary.json').is_file():
                try:
                    from agent.eval.outcome_evaluator import evaluate_session_scorecard
                    from agent.eval.post_session_learner import learn_from_session

                    sc = evaluate_session_scorecard(out_dir, write_files=True)
                    scorecard_brief = {
                        'overall': (sc.get('scores') or {}).get('overall'),
                        'safety_gate_passed': sc.get('safety_gate_passed'),
                        'failure_tags': [f.get('tag') for f in (sc.get('failure_clusters') or ())],
                    }
                    if game_name:
                        models_dir = self.sessions_root.parent / 'models' / game_name
                        lr = learn_from_session(out_dir, models_dir, scorecard=sc)
                        learning_brief = {
                            'updated': lr.get('updated'),
                            'sessions_learned': lr.get('sessions_learned'),
                            'prior_updates': lr.get('prior_updates'),
                        }
                except ImportError:
                    pass
                except Exception as exc:
                    with self._lock:
                        if self._job and self._job.get('job_id') == job_id:
                            self._log_tail.append(f'[hub-post-session-error] {type(exc).__name__}: {exc}')
            with self._lock:
                if self._job and self._job.get('job_id') == job_id:
                    stopped = bool(self._job.get('stop_requested'))
                    if summary and summary.get('end_reason') == 'stopped':
                        state = 'stopped'
                    elif rc == 0:
                        state = 'stopped' if stopped else 'completed'
                    else:
                        state = 'stopped' if stopped else 'failed'
                    self._job['state'] = state
                    self._job['exit_code'] = rc
                    self._job['ended_utc'] = _now_iso()
                    self._job['_ended_mono'] = time.monotonic()
                    self._job['summary'] = summary
                    self._job['scorecard'] = scorecard_brief
                    self._job['learning'] = learning_brief
                if self._active_proc is proc:
                    self._active_proc = None

    def stop_session(self, pause_after: bool = False) -> dict[str, Any]:
        with self._lock:
            job = self._job
            if job is None or job.get('state') != 'running':
                return {'ok': False, 'error': 'No active live QA session to stop'}
            session_dir = Path(job['session_dir'])
            job_id = str(job['job_id'])
            game = str(job['game'])
            job['stop_requested'] = True

        stop_file = session_dir / 'stop'
        try:
            stop_file.parent.mkdir(parents=True, exist_ok=True)
            stop_file.write_text(f'stop requested via live_hub at {_now_iso()}\n', encoding='utf-8')
        except OSError as exc:
            return {'ok': False, 'error': f'Failed to write stop file: {exc}', 'job_id': job_id}

        pause_res: Optional[dict[str, Any]] = None
        if pause_after:
            time.sleep(0.5)
            pause_res = self.pause_game(game)

        return {
            'ok': True,
            'job_id': job_id,
            'game': game,
            'stop_file': str(stop_file),
            'pause_result': pause_res,
        }

    def pause_game(self, game: str) -> dict[str, Any]:
        info, _card_data = self._get_game_card(game)
        card_title = str(info.get('window_title') or '').strip()
        resolved_title = card_title

        if os.name == 'nt' and card_title:
            try:
                from agent.harness.winapi import Win32, find_window_by_title
                hwnd = find_window_by_title(card_title)
                if hwnd:
                    exact = Win32().window_title(hwnd)
                    if exact:
                        resolved_title = exact
            except Exception:
                pass

        if not resolved_title:
            return {
                'ok': False,
                'game': info['game'],
                'error': 'gamecard build.window_title is empty',
            }

        env = os.environ.copy()
        env['PYTHONPATH'] = str(self.qa_dir)
        cmd = [self.python_exe, '-m', 'agent.spikes.esc_once', resolved_title]
        try:
            cp = subprocess.run(
                cmd,
                cwd=str(self.qa_dir),
                env=env,
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=15,
                check=False,
            )
        except Exception as exc:
            return {
                'ok': False,
                'game': info['game'],
                'window_title': resolved_title,
                'error': str(exc),
            }

        return {
            'ok': cp.returncode == 0,
            'game': info['game'],
            'window_title': resolved_title,
            'returncode': cp.returncode,
            'stdout': cp.stdout.strip(),
            'stderr': cp.stderr.strip(),
        }

    def _run_quickload_spike(self, game: str, action: str, extra_args: list[str], timeout_s: float) -> dict[str, Any]:
        with self._lock:
            if self._job is not None and self._job.get('state') == 'running':
                return {
                    'ok': False,
                    'error': 'Another live QA session is already active; refusing quick save/load.',
                    'active_job': self._job_snapshot_locked(),
                }
        lock = self.check_heavy_lock()
        if lock.get('exists'):
            return {'ok': False, 'error': 'active_session_lock_present', 'lock': lock}
        info, _card_data = self._get_game_card(game)
        if info['game'] != 'cyberpunk2077':
            return {'ok': False, 'game': info['game'], 'error': 'quickload_once currently supports cyberpunk2077 only'}
        card_title = str(info.get('window_title') or '').strip()
        resolved_title = card_title
        if os.name == 'nt' and card_title:
            try:
                from agent.harness.winapi import Win32, find_window_by_title
                hwnd = find_window_by_title(card_title)
                if hwnd:
                    exact = Win32().window_title(hwnd)
                    if exact:
                        resolved_title = exact
            except Exception:
                pass
        if not resolved_title:
            return {'ok': False, 'game': info['game'], 'error': 'gamecard build.window_title is empty'}
        artifacts_dir = self.sessions_root.parent
        lock_arg = lock.get('path') or str(artifacts_dir / 'heavy.lock')
        pin_arg = str(artifacts_dir / 'pinned_quicksave.json')
        env = os.environ.copy()
        env['PYTHONPATH'] = str(self.qa_dir)
        cmd = [
            self.python_exe, '-m', 'agent.spikes.quickload_once', action, resolved_title,
            '--lock-path', lock_arg,
            '--pin-path', pin_arg,
            *extra_args,
        ]
        try:
            cp = subprocess.run(
                cmd,
                cwd=str(self.qa_dir),
                env=env,
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=timeout_s,
                check=False,
            )
        except Exception as exc:
            return {'ok': False, 'game': info['game'], 'action': action, 'error': str(exc)}
        parsed: Optional[dict[str, Any]] = None
        out_txt = cp.stdout.strip()
        if out_txt:
            try:
                cand = json.loads(out_txt.splitlines()[-1])
                if isinstance(cand, dict):
                    parsed = cand
            except Exception:
                parsed = None
        return {
            'ok': cp.returncode == 0 and (parsed is None or bool(parsed.get('ok'))),
            'game': info['game'],
            'action': action,
            'window_title': resolved_title,
            'returncode': cp.returncode,
            'result': parsed,
            'stderr': cp.stderr.strip(),
        }

    def quicksave_game(
        self,
        game: str,
        allow_resume: bool = True,
        note: str = 'ManualSave-28',
        pause_after: bool = False,
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        extra = ['--note', str(note or ''), '--timeout', str(max(2.0, min(30.0, float(timeout_s))))]
        if allow_resume:
            extra.append('--allow-resume')
        if pause_after:
            extra.append('--pause-after')
        return self._run_quickload_spike(game, 'save', extra, timeout_s=max(20.0, float(timeout_s) + 15.0))

    def quickload_game(
        self,
        game: str,
        require_pinned: bool = True,
        pause_after: bool = False,
        timeout_s: float = 35.0,
        settle_s: float = 1.5,
    ) -> dict[str, Any]:
        t_val = max(5.0, min(120.0, float(timeout_s)))
        s_val = max(0.2, min(10.0, float(settle_s)))
        extra = ['--timeout', str(t_val), '--settle', str(s_val)]
        if require_pinned:
            extra.append('--require-pinned')
        if pause_after:
            extra.append('--pause-after')
        return self._run_quickload_spike(game, 'load', extra, timeout_s=t_val + s_val + 15.0)

    def render_video(
        self,
        session_dir: str,
        fps: float = 10.0,
        overlay: bool = True,
        max_frames: int = 1800,
    ) -> dict[str, Any]:
        sdir_str = str(session_dir or '').strip()
        if not sdir_str:
            raise ValueError('session_dir is required')
        sdir = Path(sdir_str)
        if not sdir.is_dir():
            return {'ok': False, 'error': f'session_dir not found: {sdir_str}'}

        res = render_session_video(
            sdir,
            fps=float(fps),
            max_frames=int(max_frames),
            overlay=bool(overlay),
        )
        if res.get('ok') and res.get('out_path'):
            url = self._to_media_url(Path(res['out_path']))
            if url:
                res['video_url'] = url
        return res

    def list_sessions(self, limit: int = 30) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        if not self.sessions_root.is_dir():
            return {'ok': True, 'sessions_root': str(self.sessions_root), 'sessions': items}

        candidates: list[tuple[float, str, Path]] = []
        for game_dir in self.sessions_root.iterdir():
            if not game_dir.is_dir():
                continue
            for sess_dir in game_dir.iterdir():
                if not sess_dir.is_dir():
                    continue
                try:
                    mtime = sess_dir.stat().st_mtime
                except OSError:
                    continue
                candidates.append((mtime, game_dir.name, sess_dir))

        candidates.sort(key=lambda t: t[0], reverse=True)
        for mtime, game_name, sess_dir in candidates[: max(1, int(limit))]:
            frames_dir = sess_dir / 'frames'
            frame_count = 0
            if frames_dir.is_dir():
                try:
                    frame_count = sum(1 for f in frames_dir.iterdir() if f.suffix.lower() == '.jpg')
                except OSError:
                    frame_count = 0
            summary = _extract_summary_metrics(sess_dir / 'summary.json')
            vid = _find_rendered_video(sess_dir)
            items.append({
                'game': game_name,
                'name': sess_dir.name,
                'path': str(sess_dir),
                'mtime_utc': datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(),
                'frame_count': frame_count,
                'has_summary': summary is not None,
                'summary': summary,
                'video_path': str(vid) if vid is not None else None,
                'video_url': self._to_media_url(vid) if vid is not None else None,
            })
        return {'ok': True, 'sessions_root': str(self.sessions_root), 'sessions': items}


# ------------------------------------------------------------------ MCP Protocol

def _mcp_tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            'name': 'game_status',
            'description': (
                'Check running game processes (by gamecard build.process), heavy.lock content, '
                'available gamecards, and active Live Hub session job state.'
            ),
            'inputSchema': {
                'type': 'object',
                'properties': {},
                'additionalProperties': False,
            },
        },
        {
            'name': 'launch_game',
            'description': 'Launch a configured game build via its gamecard executable and launch args.',
            'inputSchema': {
                'type': 'object',
                'properties': {
                    'game': {'type': 'string', 'description': 'Game ID matching qa/games/<game>/gamecard.json'},
                    'extra_args': {
                        'type': 'array',
                        'items': {'type': 'string'},
                        'description': 'Optional extra command-line arguments.',
                    },
                },
                'required': ['game'],
                'additionalProperties': False,
            },
        },
        {
            'name': 'run_live_session',
            'description': (
                'Start a managed single-instance live QA session subprocess with clean v3 env flags. '
                'Rejects if another session job is currently running.'
            ),
            'inputSchema': {
                'type': 'object',
                'properties': {
                    'game': {'type': 'string', 'description': 'Game ID from game_status'},
                    'mode': {
                        'type': 'string',
                        'enum': list(ALLOWED_MODES),
                        'default': 'mission_v3',
                    },
                    'seconds': {'type': 'number', 'default': 60.0, 'minimum': 1, 'maximum': 86400},
                    'launch_game': {'type': 'boolean', 'default': False},
                    'wait': {'type': 'boolean', 'default': False},
                    'dino_topo': {'type': 'boolean'},
                    'latent_wm': {'type': 'boolean'},
                },
                'required': ['game'],
                'additionalProperties': False,
            },
        },
        {
            'name': 'job_status',
            'description': 'Inspect current/latest managed Live Hub QA job state, log tail, and summary metrics.',
            'inputSchema': {
                'type': 'object',
                'properties': {},
                'additionalProperties': False,
            },
        },
        {
            'name': 'stop_session',
            'description': 'Write the graceful safety stop file into the active session directory and optionally pause the game.',
            'inputSchema': {
                'type': 'object',
                'properties': {
                    'pause_after': {'type': 'boolean', 'default': False},
                },
                'additionalProperties': False,
            },
        },
        {
            'name': 'pause_game',
            'description': 'Send a safe single Esc pause to the target game window via agent.spikes.esc_once.',
            'inputSchema': {
                'type': 'object',
                'properties': {
                    'game': {'type': 'string', 'description': 'Game ID from game_status'},
                },
                'required': ['game'],
                'additionalProperties': False,
            },
        },
        {
            'name': 'quicksave_game',
            'description': 'Pre-session calm-gameplay QuickSave (F5) via agent.spikes.quickload_once, pinning the written QuickSave slot on disk. Refuses while a session is running.',
            'inputSchema': {
                'type': 'object',
                'properties': {
                    'game': {'type': 'string', 'description': 'Game ID from game_status'},
                    'allow_resume': {'type': 'boolean', 'default': True},
                    'note': {'type': 'string', 'default': 'ManualSave-28'},
                    'pause_after': {'type': 'boolean', 'default': False},
                    'timeout_s': {'type': 'number', 'default': 10.0, 'minimum': 2.0, 'maximum': 30.0},
                },
                'required': ['game'],
                'additionalProperties': False,
            },
        },
        {
            'name': 'quickload_game',
            'description': 'Pre-session QuickLoad (F9) via agent.spikes.quickload_once, waiting for stable gameplay. Refuses while a session is running or in forbidden states.',
            'inputSchema': {
                'type': 'object',
                'properties': {
                    'game': {'type': 'string', 'description': 'Game ID from game_status'},
                    'require_pinned': {'type': 'boolean', 'default': True},
                    'pause_after': {'type': 'boolean', 'default': False},
                    'timeout_s': {'type': 'number', 'default': 35.0, 'minimum': 5.0, 'maximum': 120.0},
                    'settle_s': {'type': 'number', 'default': 1.5, 'minimum': 0.2, 'maximum': 10.0},
                },
                'required': ['game'],
                'additionalProperties': False,
            },
        },
        {
            'name': 'render_video',
            'description': 'Render a session overlay MP4 (or XVID AVI fallback) from frames/*.jpg and timeline.jsonl.',
            'inputSchema': {
                'type': 'object',
                'properties': {
                    'session_dir': {'type': 'string', 'description': 'Absolute path to session directory'},
                    'fps': {'type': 'number', 'default': 10.0},
                    'overlay': {'type': 'boolean', 'default': True},
                    'max_frames': {'type': 'integer', 'default': 1800},
                },
                'required': ['session_dir'],
                'additionalProperties': False,
            },
        },
    ]


def _jsonrpc_ok(req_id: Any, result: Any) -> dict[str, Any]:
    return {'jsonrpc': '2.0', 'id': req_id, 'result': result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {'code': code, 'message': message}
    if data is not None:
        err['data'] = data
    return {'jsonrpc': '2.0', 'id': req_id, 'error': err}


def dispatch_mcp(controller: LiveHubController, payload: Any) -> tuple[int, Optional[dict[str, Any]]]:
    """Handle one JSON-RPC 2.0 MCP message and return ``(http_status, body_or_None)``."""
    if not isinstance(payload, dict) or payload.get('jsonrpc') != '2.0':
        return 400, _jsonrpc_error(None, -32600, 'Invalid Request: expected JSON-RPC 2.0 object')

    method = payload.get('method')
    req_id = payload.get('id')
    params = payload.get('params')
    if params is None:
        params = {}
    if not isinstance(method, str):
        return 400, _jsonrpc_error(req_id, -32600, 'Invalid Request: missing method')
    if not isinstance(params, dict):
        return 400, _jsonrpc_error(req_id, -32602, 'Invalid params: expected JSON object')

    if method == 'notifications/initialized' or (method.startswith('notifications/') and 'id' not in payload):
        return 202, None

    if method == 'initialize':
        client_ver = params.get('protocolVersion')
        proto_ver = str(client_ver) if isinstance(client_ver, str) and client_ver else MCP_PROTOCOL_VERSION
        return 200, _jsonrpc_ok(req_id, {
            'protocolVersion': proto_ver,
            'capabilities': {
                'tools': {'listChanged': False},
            },
            'serverInfo': {
                'name': SERVER_NAME,
                'version': SERVER_VERSION,
            },
        })

    if method == 'ping':
        return 200, _jsonrpc_ok(req_id, {})

    if method == 'tools/list':
        return 200, _jsonrpc_ok(req_id, {'tools': _mcp_tool_definitions()})

    if method == 'tools/call':
        name = params.get('name')
        args = params.get('arguments')
        if args is None:
            args = {}
        if not isinstance(name, str) or name not in WHITELISTED_TOOLS:
            return 200, _jsonrpc_error(req_id, -32602, f'Unknown or non-whitelisted tool: {name!r}')
        if not isinstance(args, dict):
            return 200, _jsonrpc_error(req_id, -32602, 'Tool arguments must be a JSON object')

        try:
            if name == 'game_status':
                res = controller.game_status()
            elif name == 'launch_game':
                res = controller.launch_game(
                    game=str(args.get('game', '')),
                    extra_args=args.get('extra_args'),
                )
            elif name == 'run_live_session':
                res = controller.run_live_session(
                    game=str(args.get('game', '')),
                    mode=str(args.get('mode', 'mission_v3')),
                    seconds=float(args.get('seconds', 60.0)),
                    launch_game=bool(args.get('launch_game', False)),
                    wait=bool(args.get('wait', False)),
                    dino_topo=args.get('dino_topo') if 'dino_topo' in args else None,
                    latent_wm=args.get('latent_wm') if 'latent_wm' in args else None,
                )
            elif name == 'job_status':
                res = controller.job_status()
            elif name == 'stop_session':
                res = controller.stop_session(pause_after=bool(args.get('pause_after', False)))
            elif name == 'pause_game':
                res = controller.pause_game(game=str(args.get('game', '')))
            elif name == 'quicksave_game':
                res = controller.quicksave_game(
                    game=str(args.get('game', '')),
                    allow_resume=bool(args.get('allow_resume', True)),
                    note=str(args.get('note', 'ManualSave-28')),
                    pause_after=bool(args.get('pause_after', False)),
                    timeout_s=float(args.get('timeout_s', 10.0)),
                )
            elif name == 'quickload_game':
                res = controller.quickload_game(
                    game=str(args.get('game', '')),
                    require_pinned=bool(args.get('require_pinned', True)),
                    pause_after=bool(args.get('pause_after', False)),
                    timeout_s=float(args.get('timeout_s', 35.0)),
                    settle_s=float(args.get('settle_s', 1.5)),
                )
            elif name == 'render_video':
                res = controller.render_video(
                    session_dir=str(args.get('session_dir', '')),
                    fps=float(args.get('fps', 10.0)),
                    overlay=bool(args.get('overlay', True)),
                    max_frames=int(args.get('max_frames', 1800)),
                )
            else:
                return 200, _jsonrpc_error(req_id, -32602, f'Unknown tool: {name!r}')
        except ValueError as exc:
            return 200, _jsonrpc_error(req_id, -32602, str(exc))
        except Exception as exc:
            return 200, _jsonrpc_error(req_id, -32603, f'Tool execution failed: {type(exc).__name__}: {exc}')

        return 200, _jsonrpc_ok(req_id, {
            'content': [{'type': 'text', 'text': json.dumps(res, ensure_ascii=False, indent=2)}],
            'structuredContent': res,
            'isError': not bool(res.get('ok', True)),
        })

    return 200, _jsonrpc_error(req_id, -32601, f'Method not found: {method!r}')


# ------------------------------------------------------------------ Standalone Web UI HTML

STANDALONE_UI_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SeungminQA Live Hub</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131a26;
    --panel-2: #192233;
    --border: #263248;
    --text: #e6edf7;
    --muted: #93a4bd;
    --accent: #3b82f6;
    --accent-hover: #2563eb;
    --ok: #22c55e;
    --warn: #f59e0b;
    --danger: #ef4444;
    --cyan: #06b6d4;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }
  .wrap { max-width: 1240px; margin: 0 auto; padding: 20px; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 18px;
  }
  h1 { margin: 0; font-size: 20px; letter-spacing: 0.2px; }
  .subtitle { color: var(--muted); font-size: 13px; margin-top: 2px; }
  .pills { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .pill {
    font-size: 12px; padding: 4px 10px; border-radius: 999px;
    background: var(--panel-2); border: 1px solid var(--border); color: var(--muted);
  }
  .pill.ok { color: #86efac; border-color: #166534; background: rgba(34,197,94,0.12); }
  .pill.warn { color: #fde68a; border-color: #92400e; background: rgba(245,158,11,0.15); }
  .pill.run { color: #93c5fd; border-color: #1d4ed8; background: rgba(59,130,246,0.18); }
  .pill.err { color: #fca5a5; border-color: #991b1b; background: rgba(239,68,68,0.15); }
  .banner {
    display: none; margin-bottom: 16px; padding: 10px 14px; border-radius: 8px;
    border: 1px solid #92400e; background: rgba(245,158,11,0.12); color: #fde68a; font-size: 13px;
  }
  .grid { display: grid; grid-template-columns: 1.05fr 1fr; gap: 16px; margin-bottom: 18px; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px;
  }
  .card h2 { margin: 0 0 12px 0; font-size: 15px; color: #cbd5e1; display: flex; justify-content: space-between; align-items: center; }
  label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  select, input[type="number"] {
    width: 100%; background: var(--panel-2); color: var(--text);
    border: 1px solid var(--border); border-radius: 7px; padding: 9px 10px; font-size: 14px;
  }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }
  .field { margin-bottom: 12px; }
  .check { display: flex; align-items: center; gap: 8px; font-size: 13px; color: var(--muted); margin-bottom: 14px; cursor: pointer; }
  .actions { display: flex; flex-wrap: wrap; gap: 10px; }
  button {
    border: 1px solid var(--border); background: var(--panel-2); color: var(--text);
    padding: 9px 14px; border-radius: 8px; font-size: 13px; font-weight: 600; cursor: pointer;
    transition: background 0.15s, opacity 0.15s;
  }
  button:hover:not(:disabled) { background: #233046; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; font-size: 14px; padding: 10px 18px; }
  button.primary:hover:not(:disabled) { background: var(--accent-hover); }
  button.danger { background: rgba(239,68,68,0.18); border-color: #991b1b; color: #fecaca; }
  button.danger:hover:not(:disabled) { background: rgba(239,68,68,0.32); }
  button.sm { padding: 5px 10px; font-size: 12px; }
  .meta { font-size: 12px; color: var(--muted); margin-top: 8px; }
  .logbox {
    background: #060910; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px; height: 210px; overflow-y: auto; font-family: Consolas, monospace;
    font-size: 12px; color: #cbd5e1; white-space: pre-wrap; word-break: break-word;
  }
  .kv { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 10px; }
  .kv-item { background: var(--panel-2); border: 1px solid var(--border); border-radius: 7px; padding: 8px 10px; }
  .kv-item .k { font-size: 11px; color: var(--muted); }
  .kv-item .v { font-size: 14px; font-weight: 600; margin-top: 2px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 12px; }
  tr:hover td { background: rgba(255,255,255,0.02); }
  .toast {
    position: fixed; right: 20px; bottom: 20px; max-width: 420px;
    background: var(--panel-2); border: 1px solid var(--border); color: var(--text);
    padding: 10px 14px; border-radius: 8px; font-size: 13px; display: none; z-index: 50;
  }
  .modal {
    display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.78);
    align-items: center; justify-content: center; z-index: 100; padding: 20px;
  }
  .modal-box {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    max-width: 960px; width: 100%; padding: 16px;
  }
  .modal-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
  video { width: 100%; max-height: 70vh; background: #000; border-radius: 6px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>SeungminQA Live Hub</h1>
      <div class="subtitle">Standalone 1-Click Local QA Console &amp; Shared Loopback MCP Backend</div>
    </div>
    <div class="pills">
      <span id="hubPill" class="pill ok">Hub Ready</span>
      <span id="mcpPill" class="pill">MCP: /mcp</span>
      <span id="procPill" class="pill">Games Running: 0</span>
    </div>
  </header>

  <div id="lockBanner" class="banner"></div>

  <div class="grid">
    <section class="card">
      <h2>1-Click Live QA Control</h2>
      <div class="field">
        <label for="gameSelect">Game Build (from qa/games/*/gamecard.json)</label>
        <select id="gameSelect"></select>
        <div id="gameMeta" class="meta">Loading gamecards...</div>
      </div>
      <div class="row">
        <div>
          <label for="modeSelect">Scenario / Mode</label>
          <select id="modeSelect">
            <option value="dry_smoke">dry_smoke — Dry Smoke (No Input)</option>
            <option value="topo_pure">topo_pure — Topo Pure (Frontier Nav)</option>
            <option value="mission_v3" selected>mission_v3 — Mission v3 (Semantic + Servo)</option>
            <option value="full_v3">full_v3 — Full v3 (WorldModel + Topo + Servo)</option>
          </select>
        </div>
        <div>
          <label for="secondsInput">Duration (seconds)</label>
          <input id="secondsInput" type="number" min="5" max="3600" value="60" />
        </div>
      </div>
      <label class="check">
        <input id="launchCheck" type="checkbox" />
        Auto-launch game build if process is not running
      </label>
      <div class="actions">
        <button id="startBtn" class="primary" onclick="startSession()">Start QA Session</button>
        <button id="stopBtn" class="danger" onclick="stopSession(false)" disabled>Stop Session</button>
        <button id="launchBtn" onclick="launchGame()">Launch Game</button>
        <button id="pauseBtn" onclick="pauseGame()">Pause Game (Esc)</button>
      </div>
    </section>

    <section class="card">
      <h2>
        Live Job Monitor
        <span id="jobBadge" class="pill">idle</span>
      </h2>
      <div class="kv">
        <div class="kv-item"><div class="k">Game / Mode</div><div id="kvTarget" class="v">-</div></div>
        <div class="kv-item"><div class="k">Elapsed / Exit</div><div id="kvElapsed" class="v">-</div></div>
        <div class="kv-item"><div class="k">Summary</div><div id="kvSummary" class="v">-</div></div>
      </div>
      <div id="logBox" class="logbox">Waiting for session activity...</div>
    </section>
  </div>

  <section class="card">
    <h2>
      Recent Sessions &amp; Overlay Videos
      <button class="sm" onclick="refreshSessions()">Refresh</button>
    </h2>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Game</th>
            <th>Session</th>
            <th>End Reason</th>
            <th>Events / Frames</th>
            <th>Incidents</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody id="sessionsBody">
          <tr><td colspan="6" style="color:var(--muted);">Loading sessions...</td></tr>
        </tbody>
      </table>
    </div>
  </section>
</div>

<div id="videoModal" class="modal" onclick="if(event.target===this) closeVideo()">
  <div class="modal-box">
    <div class="modal-head">
      <strong id="videoTitle">Session Overlay Video</strong>
      <button class="sm" onclick="closeVideo()">Close</button>
    </div>
    <video id="videoPlayer" controls></video>
  </div>
</div>

<div id="toast" class="toast"></div>

<script>
let cachedGames = [];

function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.display = 'block';
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { el.style.display = 'none'; }, 4000);
}

async function api(method, path, body) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    opts.headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  return await res.json();
}

function updateGameMeta() {
  const sel = document.getElementById('gameSelect');
  const g = cachedGames.find(x => x.game === sel.value);
  const meta = document.getElementById('gameMeta');
  if (!g) { meta.textContent = 'No gamecards discovered.'; return; }
  const runTxt = g.running ? ('RUNNING pid=' + g.pids.join(',')) : 'not running';
  const exeTxt = g.executable_exists ? 'exe ok' : 'exe missing/unset';
  meta.textContent = `${g.title} | process=${g.process || '-'} (${runTxt}) | ${exeTxt}`;
}

function renderStatus(data) {
  document.getElementById('mcpPill').textContent = 'MCP: ' + location.origin + '/mcp';
  const runningCount = (data.running_games || []).length;
  const procPill = document.getElementById('procPill');
  procPill.textContent = 'Games Running: ' + runningCount;
  procPill.className = 'pill ' + (runningCount > 0 ? 'ok' : '');

  const lockBanner = document.getElementById('lockBanner');
  if (data.heavy_lock && data.heavy_lock.exists) {
    lockBanner.style.display = 'block';
    lockBanner.textContent = `heavy.lock active (${data.heavy_lock.path}): ${data.heavy_lock.content || '(empty)'}`;
  } else {
    lockBanner.style.display = 'none';
  }

  const sel = document.getElementById('gameSelect');
  const prev = sel.value;
  cachedGames = data.games || [];
  if (sel.options.length !== cachedGames.length) {
    sel.innerHTML = '';
    for (const g of cachedGames) {
      const opt = document.createElement('option');
      opt.value = g.game;
      opt.textContent = `${g.game} — ${g.title}` + (g.running ? ' [RUNNING]' : '');
      sel.appendChild(opt);
    }
    if (prev && cachedGames.some(g => g.game === prev)) sel.value = prev;
  } else {
    for (let i = 0; i < cachedGames.length; i++) {
      const g = cachedGames[i];
      sel.options[i].textContent = `${g.game} — ${g.title}` + (g.running ? ' [RUNNING]' : '');
    }
  }
  updateGameMeta();

  const job = data.job || { state: 'idle', active: false };
  const badge = document.getElementById('jobBadge');
  badge.textContent = job.state || 'idle';
  badge.className = 'pill ' + (
    job.state === 'running' ? 'run' :
    job.state === 'completed' ? 'ok' :
    job.state === 'failed' ? 'err' :
    job.state === 'stopped' ? 'warn' : ''
  );
  document.getElementById('startBtn').disabled = !!job.active;
  document.getElementById('stopBtn').disabled = !job.active;

  document.getElementById('kvTarget').textContent = job.game ? `${job.game} / ${job.mode}` : '-';
  const elTxt = job.elapsed_s !== undefined ? `${job.elapsed_s}s` : '-';
  const rcTxt = job.exit_code !== null && job.exit_code !== undefined ? `exit=${job.exit_code}` : (job.active ? 'running' : '-');
  document.getElementById('kvElapsed').textContent = `${elTxt} (${rcTxt})`;

  if (job.summary) {
    document.getElementById('kvSummary').textContent =
      `${job.summary.end_reason || '-'} | ev=${job.summary.events || 0} | inc=${job.summary.incidents_count || 0}`;
  } else {
    document.getElementById('kvSummary').textContent = job.active ? 'in progress...' : '-';
  }

  const logBox = document.getElementById('logBox');
  if (job.log_tail && job.log_tail.length) {
    logBox.textContent = job.log_tail.join('\\n');
    logBox.scrollTop = logBox.scrollHeight;
  }
}

async function refreshStatus() {
  try {
    const data = await api('GET', '/api/status');
    renderStatus(data);
  } catch (e) {
    document.getElementById('hubPill').textContent = 'Hub Disconnected';
    document.getElementById('hubPill').className = 'pill err';
  }
}

async function refreshSessions() {
  const tbody = document.getElementById('sessionsBody');
  try {
    const data = await api('GET', '/api/sessions');
    const rows = data.sessions || [];
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="6" style="color:var(--muted);">No sessions found yet.</td></tr>';
      return;
    }
    tbody.innerHTML = '';
    for (const s of rows) {
      const tr = document.createElement('tr');
      const endReason = s.summary ? (s.summary.end_reason || '-') : '-';
      const events = s.summary ? (s.summary.events || 0) : '-';
      const inc = s.summary ? (s.summary.incidents_count || 0) : '-';
      const vidBtn = s.video_url
        ? `<button class="sm" onclick="openVideo('${s.video_url}', '${s.game}/${s.name}')">Watch MP4</button> `
        : '';
      const safePath = s.path.replace(/\\\\/g, '\\\\\\\\').replace(/'/g, "\\\\'");
      tr.innerHTML = `
        <td>${s.game}</td>
        <td><code>${s.name}</code></td>
        <td>${endReason}</td>
        <td>${events} / ${s.frame_count}f</td>
        <td>${inc}</td>
        <td>
          ${vidBtn}
          <button class="sm" onclick="renderVideo('${safePath}')">Render Video</button>
        </td>`;
      tbody.appendChild(tr);
    }
  } catch (e) {
    tbody.innerHTML = '<tr><td colspan="6" style="color:#fca5a5;">Failed to load sessions.</td></tr>';
  }
}

async function startSession() {
  const game = document.getElementById('gameSelect').value;
  const mode = document.getElementById('modeSelect').value;
  const seconds = Number(document.getElementById('secondsInput').value || 60);
  const launch_game = document.getElementById('launchCheck').checked;
  const res = await api('POST', '/api/run', { game, mode, seconds, launch_game });
  toast(res.ok ? `Started ${game} (${mode}, ${seconds}s)` : `Error: ${res.error}`);
  await refreshStatus();
  setTimeout(refreshSessions, 1500);
}

async function stopSession(pauseAfter) {
  const res = await api('POST', '/api/stop', { pause_after: !!pauseAfter });
  toast(res.ok ? 'Stop file written for active session' : `Error: ${res.error}`);
  await refreshStatus();
}

async function launchGame() {
  const game = document.getElementById('gameSelect').value;
  const res = await api('POST', '/api/launch', { game });
  toast(res.ok ? (res.already_running ? `${game} already running` : `Launched ${game} (pid=${res.pid})`) : `Error: ${res.error}`);
  await refreshStatus();
}

async function pauseGame() {
  const game = document.getElementById('gameSelect').value;
  const res = await api('POST', '/api/pause', { game });
  toast(res.ok ? `Pause sent to ${game}` : `Pause failed: ${res.error || res.stdout || res.stderr}`);
}

async function renderVideo(sessionDir) {
  toast('Rendering overlay video...');
  const res = await api('POST', '/api/video', { session_dir: sessionDir, fps: 10.0, overlay: true });
  if (res.ok) {
    toast(`Rendered ${res.frames_written} frames (${res.codec}, ${res.duration_s}s)`);
    await refreshSessions();
    if (res.video_url) openVideo(res.video_url, res.out_path);
  } else {
    toast(`Video render failed: ${res.error}`);
  }
}

function openVideo(url, title) {
  document.getElementById('videoTitle').textContent = title;
  const player = document.getElementById('videoPlayer');
  player.src = url + '&t=' + Date.now();
  document.getElementById('videoModal').style.display = 'flex';
}

function closeVideo() {
  const player = document.getElementById('videoPlayer');
  player.pause();
  player.removeAttribute('src');
  document.getElementById('videoModal').style.display = 'none';
}

document.getElementById('gameSelect').addEventListener('change', updateGameMeta);
refreshStatus();
refreshSessions();
setInterval(refreshStatus, 1500);
setInterval(refreshSessions, 8000);
</script>
</body>
</html>
"""


# ------------------------------------------------------------------ HTTP Server

class LiveHubServer(ThreadingHTTPServer):
    """Loopback-only ThreadingHTTPServer hosting both Standalone UI and MCP."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        controller: LiveHubController,
    ) -> None:
        host, port = server_address
        _validate_loopback(host)
        self.controller = controller
        super().__init__((host, int(port)), _LiveHubHandler)


class _LiveHubHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Quiet default stderr logging in tests unless verbose env flag is set.
        if os.environ.get('SQA_HUB_VERBOSE') == '1':
            super().log_message(format, *args)

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: Optional[dict[str, str]] = None,
    ) -> None:
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _send_json(self, status: int, data: Any) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self._send_bytes(status, raw, 'application/json; charset=utf-8')

    def _read_json_body(self) -> tuple[Optional[Any], Optional[str]]:
        try:
            length = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            return None, 'Invalid Content-Length header'
        if length < 0 or length > _MAX_BODY_BYTES:
            return None, 'Request body too large or invalid'
        if length == 0:
            return {}, None
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode('utf-8')), None
        except (UnicodeDecodeError, ValueError) as exc:
            return None, f'Malformed JSON: {exc}'

    @property
    def controller(self) -> LiveHubController:
        return self.server.controller  # type: ignore[attr-defined]

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ('/', '/index.html'):
            self._send_bytes(200, STANDALONE_UI_HTML.encode('utf-8'), 'text/html; charset=utf-8')
            return

        if path == '/api/status':
            self._send_json(200, self.controller.game_status())
            return

        if path == '/api/games':
            self._send_json(200, {'ok': True, 'games': self.controller.discover_games()})
            return

        if path == '/api/sessions':
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                limit = int(qs.get('limit', ['30'])[0])
            except ValueError:
                limit = 30
            self._send_json(200, self.controller.list_sessions(limit=limit))
            return

        if path == '/api/media':
            qs = urllib.parse.parse_qs(parsed.query)
            rel = qs.get('path', [''])[0]
            fpath = self.controller.resolve_media_path(rel)
            if fpath is None:
                self._send_json(404, {'ok': False, 'error': 'Media file not found or disallowed'})
                return
            ctype, _ = mimetypes.guess_type(str(fpath))
            ctype = ctype or 'application/octet-stream'
            try:
                data = fpath.read_bytes()
            except OSError as exc:
                self._send_json(500, {'ok': False, 'error': str(exc)})
                return
            self._send_bytes(200, data, ctype)
            return

        if path == '/mcp':
            self._send_bytes(405, b'', 'text/plain; charset=utf-8', {'Allow': 'POST'})
            return

        self._send_json(404, {'ok': False, 'error': f'Not found: {path}'})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        body, err = self._read_json_body()
        if err is not None:
            if path == '/mcp':
                self._send_json(400, _jsonrpc_error(None, -32700, err))
            else:
                self._send_json(400, {'ok': False, 'error': err})
            return

        if path == '/mcp':
            status, resp = dispatch_mcp(self.controller, body)
            if resp is None:
                self._send_bytes(status, b'', 'application/json; charset=utf-8')
            else:
                self._send_json(status, resp)
            return

        if not isinstance(body, dict):
            self._send_json(400, {'ok': False, 'error': 'Expected JSON object body'})
            return

        try:
            if path == '/api/launch':
                res = self.controller.launch_game(
                    game=str(body.get('game', '')),
                    extra_args=body.get('extra_args'),
                )
                self._send_json(200 if res.get('ok') else 400, res)
                return

            if path == '/api/run':
                res = self.controller.run_live_session(
                    game=str(body.get('game', '')),
                    mode=str(body.get('mode', 'mission_v3')),
                    seconds=float(body.get('seconds', 60.0)),
                    launch_game=bool(body.get('launch_game', False)),
                    wait=bool(body.get('wait', False)),
                    dino_topo=body.get('dino_topo') if 'dino_topo' in body else None,
                    latent_wm=body.get('latent_wm') if 'latent_wm' in body else None,
                )
                self._send_json(200 if res.get('ok') else 409, res)
                return

            if path == '/api/stop':
                res = self.controller.stop_session(pause_after=bool(body.get('pause_after', False)))
                self._send_json(200 if res.get('ok') else 409, res)
                return

            if path == '/api/pause':
                res = self.controller.pause_game(game=str(body.get('game', '')))
                self._send_json(200 if res.get('ok') else 400, res)
                return

            if path == '/api/video':
                res = self.controller.render_video(
                    session_dir=str(body.get('session_dir', '')),
                    fps=float(body.get('fps', 10.0)),
                    overlay=bool(body.get('overlay', True)),
                    max_frames=int(body.get('max_frames', 1800)),
                )
                self._send_json(200 if res.get('ok') else 400, res)
                return
        except ValueError as exc:
            self._send_json(400, {'ok': False, 'error': str(exc)})
            return
        except Exception as exc:
            self._send_json(500, {'ok': False, 'error': f'{type(exc).__name__}: {exc}'})
            return

        self._send_json(404, {'ok': False, 'error': f'Not found: {path}'})


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    qa_dir: Optional[Path] = None,
    sessions_root: Optional[Path] = None,
    python_exe: Optional[str] = None,
    heavy_lock_paths: Optional[Sequence[Path]] = None,
) -> LiveHubServer:
    resolved_qa = Path(qa_dir).resolve() if qa_dir is not None else Path(__file__).resolve().parents[2]
    resolved_sessions = (
        Path(sessions_root).resolve()
        if sessions_root is not None
        else (resolved_qa.parent / 'artifacts' / 'sessions')
    )
    controller = LiveHubController(
        qa_dir=resolved_qa,
        sessions_root=resolved_sessions,
        python_exe=python_exe,
        heavy_lock_paths=heavy_lock_paths,
    )
    return LiveHubServer((host, int(port)), controller)


def main(argv: Optional[Sequence[str]] = None) -> int:
    default_qa = Path(__file__).resolve().parents[2]
    default_sessions = default_qa.parent / 'artifacts' / 'sessions'

    parser = argparse.ArgumentParser(
        prog='python -m agent.service.live_hub',
        description='SeungminQA Live Hub (Loopback Standalone Web UI + Streamable HTTP MCP).',
    )
    parser.add_argument('--host', default=DEFAULT_HOST, help='Loopback host only (default: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT, help='Listen port (default: 18765)')
    parser.add_argument('--qa-dir', type=Path, default=default_qa, help='Path to qa/ directory')
    parser.add_argument('--sessions-root', type=Path, default=default_sessions, help='Shared sessions root directory')
    parser.add_argument('--python', dest='python_exe', default=sys.executable, help='Python executable for child jobs')
    args = parser.parse_args(argv)

    server = create_server(
        host=args.host,
        port=args.port,
        qa_dir=args.qa_dir,
        sessions_root=args.sessions_root,
        python_exe=args.python_exe,
    )
    actual_host, actual_port = server.server_address[:2]
    sys.stdout.write(
        f'[{SERVER_NAME}] Listening on http://{actual_host}:{actual_port}/\n'
        f'[{SERVER_NAME}] Standalone UI : http://{actual_host}:{actual_port}/\n'
        f'[{SERVER_NAME}] MCP Endpoint  : http://{actual_host}:{actual_port}/mcp\n'
        f'[{SERVER_NAME}] QA Dir        : {server.controller.qa_dir}\n'
        f'[{SERVER_NAME}] Sessions Root : {server.controller.sessions_root}\n'
    )
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
