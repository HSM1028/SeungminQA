"""Self-contained session overlay video renderer (OpenCV + NumPy, no ffmpeg required).

Reads ``frames/*.jpg`` sorted numerically by ``<t_ns>_<frame_id>`` and aligns
each frame with ``timeline.jsonl`` events to render a translucent top HUD bar.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from agent.timeline.store import read_events

_NS = 1_000_000_000
_FRAME_RE = re.compile(r'^(\d+)_(\d+)\.jpg$', re.IGNORECASE)


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _ascii_clean(text: Any, max_len: int = 64) -> str:
    raw = str(text if text is not None else '')
    cleaned = ''.join(ch if 32 <= ord(ch) <= 126 else '?' for ch in raw)
    cleaned = ' '.join(cleaned.split())
    if len(cleaned) > max_len:
        return cleaned[: max(1, max_len - 3)] + '...'
    return cleaned


def _list_sorted_frames(frames_dir: Path) -> list[tuple[int, int, Path]]:
    if not frames_dir.is_dir():
        return []
    entries: list[tuple[int, int, Path]] = []
    for item in frames_dir.iterdir():
        if not item.is_file():
            continue
        m = _FRAME_RE.match(item.name)
        if not m:
            continue
        entries.append((int(m.group(1)), int(m.group(2)), item))
    entries.sort(key=lambda t: (t[0], t[1]))
    return entries


def _load_timeline(session_dir: Path) -> list[dict[str, Any]]:
    tl_path = session_dir / 'timeline.jsonl'
    if not tl_path.is_file():
        return []
    try:
        events = read_events(str(tl_path))
    except OSError:
        return []
    valid = [ev for ev in events if isinstance(ev, dict) and _is_num(ev.get('t_ns'))]
    valid.sort(key=lambda ev: int(ev['t_ns']))
    return valid


def _load_session_name(session_dir: Path, events: Sequence[dict[str, Any]]) -> str:
    summary_path = session_dir / 'summary.json'
    if summary_path.is_file():
        try:
            data = json.loads(summary_path.read_text(encoding='utf-8'))
            if isinstance(data, dict):
                game = data.get('game')
                sess = data.get('session')
                if game and sess:
                    return f'{game}/{sess}'
                if sess:
                    return str(sess)
        except (OSError, ValueError):
            pass
    for ev in events:
        if ev.get('kind') == 'session_start':
            d = ev.get('data') if isinstance(ev.get('data'), dict) else {}
            game = d.get('game')
            if game:
                return f'{game}/{session_dir.name}'
    return session_dir.name


class _HudState:
    """Incremental timeline state aligned up to the current frame timestamp."""

    def __init__(self) -> None:
        self.state: str = 'unknown'
        self.state_class: str = ''
        self.topo_node: Optional[int] = None
        self.topo_nodes: int = 0
        self.topo_looping: bool = False
        self.topo_novelty: Optional[float] = None
        self.semantic_hint: str = '-'
        self.bumps: int = 0
        self.servo_active: bool = False
        self.servo_status: str = 'OFF'
        self.subgoal_label: str = '-'
        self.ads_on: bool = False
        self.slm_busy: bool = False
        self.vis_aim_label: str = ''
        self.aff_cols: Optional[dict[str, list[float]]] = None

    def apply(self, ev: dict[str, Any]) -> None:
        kind = ev.get('kind')
        data = ev.get('data') if isinstance(ev.get('data'), dict) else {}

        if kind == 'belief_change':
            target = data.get('to') or data.get('state')
            if target is not None:
                self.state = str(target)
            cls = data.get('state_class')
            if cls is not None:
                self.state_class = str(cls)
        elif kind == 'observation' and self.state == 'unknown':
            obs_state = data.get('state')
            if obs_state is not None:
                self.state = str(obs_state)
        elif kind == 'topo_node_new':
            if isinstance(data.get('node_id'), int):
                self.topo_node = data['node_id']
            if isinstance(data.get('nodes'), int):
                self.topo_nodes = data['nodes']
        elif kind == 'topo_loop_enter':
            self.topo_looping = True
            if isinstance(data.get('node_id'), int):
                self.topo_node = data['node_id']
            if isinstance(data.get('nodes'), int):
                self.topo_nodes = data['nodes']
            if _is_num(data.get('novelty')):
                self.topo_novelty = float(data['novelty'])
        elif kind == 'topo_loop_exit':
            self.topo_looping = False
            if isinstance(data.get('node_id'), int):
                self.topo_node = data['node_id']
            if _is_num(data.get('novelty')):
                self.topo_novelty = float(data['novelty'])
        elif kind in ('topo_step', 'topo_nav'):
            if isinstance(data.get('node_id'), int):
                self.topo_node = data['node_id']
            if isinstance(data.get('nodes'), int):
                self.topo_nodes = data['nodes']
            if isinstance(data.get('active_loop'), bool):
                self.topo_looping = data['active_loop']
            elif isinstance(data.get('looping'), bool):
                self.topo_looping = data['looping']
            if _is_num(data.get('novelty')):
                self.topo_novelty = float(data['novelty'])
        elif kind == 'semantic_hint':
            mode = data.get('suggested_mode') or 'hint'
            reason = data.get('reason') or ''
            if reason:
                self.semantic_hint = f'{mode}: {reason}'
            else:
                self.semantic_hint = str(mode)
        elif kind == 'semantic_prompt_verdict':
            allow = data.get('allow')
            risk = data.get('risk') or 'unknown'
            verdict = 'ALLOW' if allow else 'BLOCK'
            self.semantic_hint = f'prompt={verdict}({risk})'
        elif kind == 'recovery_start':
            if data.get('class') == 'stuck':
                self.bumps += 1
        elif kind in ('bump', 'blocked'):
            self.bumps += 1
        elif kind == 'servo_start':
            self.servo_active = True
            policy = data.get('policy') or 'active'
            hz = data.get('hz')
            self.servo_status = f'ON({policy}@{hz:.0f}Hz)' if _is_num(hz) else f'ON({policy})'
        elif kind == 'servo_end':
            self.servo_active = False
            reason = data.get('reason') or 'done'
            steps = data.get('steps')
            if isinstance(steps, int):
                self.servo_status = f'IDLE({reason}, {steps}st)'
            else:
                self.servo_status = f'IDLE({reason})'
        elif kind == 'subgoal_start':
            gk = str(data.get('kind') or '?')
            src = str(data.get('source') or '')
            self.subgoal_label = f'{gk}[{src}]'
        elif kind == 'subgoal_end':
            self.subgoal_label = '-'
        elif kind == 'ads_start':
            self.ads_on = True
        elif kind == 'ads_end':
            self.ads_on = False
        elif kind == 'slm_request':
            self.slm_busy = True
        elif kind in ('slm_response', 'slm_rejected', 'slm_timeout'):
            self.slm_busy = False
        elif kind == 'visual_aim_track':
            p = data.get('prob')
            y = data.get('yaw')
            self.vis_aim_label = f'VIS({p:.2f},{y:+.0f}d)' if (_is_num(p) and _is_num(y)) else 'VIS'
        elif kind == 'combat_end':
            self.ads_on = False
            self.vis_aim_label = ''
        elif kind == 'affordance_hint':
            wk, cl, tr, hd = data.get('walk'), data.get('climb'), data.get('trap'), data.get('head')
            if all(isinstance(v, list) and len(v) == 16 for v in (wk, cl, tr, hd)):
                self.aff_cols = {'walk': wk, 'climb': cl, 'trap': tr, 'head': hd}


def _draw_overlay(
    frame_bgr: np.ndarray,
    session_name: str,
    elapsed_s: float,
    hud: _HudState,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    bar_h = max(48, min(68, int(round(h * 0.085))))
    out = frame_bgr.copy()

    # Translucent dark HUD strip along top edge.
    overlay_region = out[0:bar_h, 0:w].astype(np.float32)
    bg = np.zeros_like(overlay_region)
    bg[:, :, 0] = 28.0  # B
    bg[:, :, 1] = 20.0  # G
    bg[:, :, 2] = 16.0  # R
    alpha = 0.72
    blended = (overlay_region * (1.0 - alpha) + bg * alpha).clip(0, 255).astype(np.uint8)
    out[0:bar_h, 0:w] = blended
    cv2.line(out, (0, bar_h - 1), (w, bar_h - 1), (190, 145, 70), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48 if w >= 900 else (0.40 if w >= 600 else 0.34)
    thickness = 1
    y1 = int(bar_h * 0.40)
    y2 = int(bar_h * 0.82)
    x_pad = 10

    state_label = hud.state
    if hud.state_class and hud.state_class != hud.state:
        state_label = f'{hud.state}({hud.state_class})'

    if hud.topo_node is not None:
        loop_tag = 'LOOP' if hud.topo_looping else 'OK'
        topo_label = f'N{hud.topo_node}/{hud.topo_nodes} [{loop_tag}]'
    elif hud.topo_nodes > 0:
        topo_label = f'{hud.topo_nodes} nodes'
    else:
        topo_label = '-'

    line1_parts = [
        (_ascii_clean(session_name, 34), (240, 240, 245)),
        (f't={elapsed_s:6.1f}s', (185, 225, 255)),
        (
            f'STATE:{_ascii_clean(state_label, 24)}',
            (110, 235, 140) if hud.state_class == 'gameplay' else (120, 200, 255),
        ),
        (
            f'TOPO:{_ascii_clean(topo_label, 22)}',
            (95, 190, 255) if hud.topo_looping else (200, 230, 210),
        ),
    ]
    line2_parts = [
        (f'BUMPS:{hud.bumps}', (110, 185, 255) if hud.bumps > 0 else (200, 205, 210)),
        (f'SG:{_ascii_clean(hud.subgoal_label, 28)}', (130, 240, 220) if hud.subgoal_label != '-' else (175, 180, 190)),
        (
            f'SERVO:{_ascii_clean(hud.servo_status, 20)}',
            (95, 120, 255) if hud.servo_active else (185, 195, 205),
        ),
        (f'SEM:{_ascii_clean(hud.semantic_hint, 40)}', (245, 215, 120)),
    ]
    if hud.ads_on:
        line1_parts.append(('ADS', (80, 220, 255)))
    if hud.vis_aim_label:
        line1_parts.append((hud.vis_aim_label, (120, 150, 255)))
    if hud.slm_busy:
        line1_parts.append(('VLM*', (100, 230, 255)))

    def _draw_row(parts: list[tuple[str, tuple[int, int, int]]], y: int) -> None:
        x = x_pad
        sep = '  |  '
        sep_w = cv2.getTextSize(sep, font, scale, thickness)[0][0]
        for idx, (txt, color) in enumerate(parts):
            if idx > 0:
                if x + sep_w >= w - x_pad:
                    break
                cv2.putText(out, sep, (x, y), font, scale, (110, 115, 125), thickness, cv2.LINE_AA)
                x += sep_w
            if x >= w - x_pad:
                break
            cv2.putText(out, txt, (x + 1, y + 1), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)
            cv2.putText(out, txt, (x, y), font, scale, color, thickness, cv2.LINE_AA)
            x += cv2.getTextSize(txt, font, scale, thickness)[0][0]

    _draw_row(line1_parts, y1)
    _draw_row(line2_parts, y2)

    # v5.7 Showcase bottom 16-column Spatial Affordance heatmap bar (only drawn when present)
    if hud.aff_cols is not None and h >= 120 and w >= 160:
        strip_h = max(10, min(18, int(round(h * 0.022))))
        y0 = h - strip_h
        base_reg = out[y0:h, 0:w].astype(np.float32)
        bar = np.zeros_like(base_reg)
        wk, cl, tr, hd = hud.aff_cols['walk'], hud.aff_cols['climb'], hud.aff_cols['trap'], hud.aff_cols['head']
        for c in range(16):
            x0 = int(round(c * w / 16.0))
            x1 = int(round((c + 1) * w / 16.0))
            vals = [(float(wk[c]), (80, 220, 90)), (float(cl[c]), (50, 220, 255)),
                    (float(tr[c]), (60, 75, 240)), (float(hd[c]), (220, 80, 220))]
            best_v, bgr = max(vals, key=lambda kv: kv[0])
            gain = max(0.12, min(1.0, best_v))
            bar[:, x0:x1, 0] = bgr[0] * gain
            bar[:, x0:x1, 1] = bgr[1] * gain
            bar[:, x0:x1, 2] = bgr[2] * gain
        out[y0:h, 0:w] = (base_reg * 0.45 + bar * 0.55).clip(0, 255).astype(np.uint8)
        for c in range(1, 16):
            xg = int(round(c * w / 16.0))
            cv2.line(out, (xg, y0), (xg, h - 1), (30, 30, 35), 1)
    return out


def _read_bgr(path: Path) -> Optional[np.ndarray]:
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _open_writer(
    target_path: Path,
    fps: float,
    size: tuple[int, int],
) -> tuple[Optional[cv2.VideoWriter], Path, Optional[str]]:
    candidates: list[tuple[str, Path]] = [('mp4v', target_path)]
    avi_fallback = target_path.with_suffix('.avi')
    candidates.append(('XVID', avi_fallback))

    for codec, cand_path in candidates:
        cand_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(cand_path), fourcc, float(fps), size)
        if writer.isOpened():
            return writer, cand_path, codec
        writer.release()
    return None, target_path, None


def render_session_video(
    session_dir: str | Path,
    out_path: Optional[str | Path] = None,
    fps: float = 10.0,
    max_frames: int = 1800,
    overlay: bool = True,
) -> dict[str, Any]:
    """Render a session's recorded frames into an MP4 (or XVID AVI fallback) video.

    Returns ``{ok, out_path, frames_written, fps, duration_s, width, height, codec}``.
    """
    sdir = Path(session_dir)
    fps_val = float(fps) if _is_num(fps) and float(fps) > 0 else 10.0
    default_name = 'session_overlay.mp4' if overlay else 'session_raw.mp4'
    target = Path(out_path) if out_path is not None else (sdir / 'report' / default_name)

    if not sdir.is_dir():
        return {
            'ok': False,
            'out_path': str(target),
            'frames_written': 0,
            'fps': fps_val,
            'duration_s': 0.0,
            'width': 0,
            'height': 0,
            'codec': None,
            'error': f'session_dir not found: {sdir}',
        }

    frames = _list_sorted_frames(sdir / 'frames')
    if max_frames is not None and int(max_frames) > 0:
        frames = frames[: int(max_frames)]
    if not frames:
        return {
            'ok': False,
            'out_path': str(target),
            'frames_written': 0,
            'fps': fps_val,
            'duration_s': 0.0,
            'width': 0,
            'height': 0,
            'codec': None,
            'error': f'no matching frames/*.jpg found in {sdir}',
        }

    # Probe first readable frame for output geometry.
    first_img: Optional[np.ndarray] = None
    for _, _, fpath in frames:
        first_img = _read_bgr(fpath)
        if first_img is not None:
            break
    if first_img is None:
        return {
            'ok': False,
            'out_path': str(target),
            'frames_written': 0,
            'fps': fps_val,
            'duration_s': 0.0,
            'width': 0,
            'height': 0,
            'codec': None,
            'error': 'all frame files failed to decode',
        }

    height, width = int(first_img.shape[0]), int(first_img.shape[1])
    events = _load_timeline(sdir)
    session_name = _load_session_name(sdir, events)

    starts = [int(ev['t_ns']) for ev in events if ev.get('kind') == 'session_start']
    t0_ns = starts[0] if starts else (min(int(events[0]['t_ns']), frames[0][0]) if events else frames[0][0])

    def _encode_with(codec_list: Sequence[tuple[str, Path]]) -> tuple[int, Optional[Path], Optional[str]]:
        for codec, cand_path in codec_list:
            cand_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(cand_path), fourcc, fps_val, (width, height))
            if not writer.isOpened():
                writer.release()
                continue
            hud = _HudState()
            ev_idx = 0
            written = 0
            try:
                for t_ns, _fid, fpath in frames:
                    while ev_idx < len(events) and int(events[ev_idx]['t_ns']) <= t_ns:
                        hud.apply(events[ev_idx])
                        ev_idx += 1
                    img = _read_bgr(fpath)
                    if img is None:
                        continue
                    if img.shape[1] != width or img.shape[0] != height:
                        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
                    if overlay:
                        elapsed_s = max(0.0, (t_ns - t0_ns) / _NS)
                        img = _draw_overlay(img, session_name, elapsed_s, hud)
                    writer.write(img)
                    written += 1
            finally:
                writer.release()
            if written > 0 and cand_path.is_file() and cand_path.stat().st_size > 0:
                return written, cand_path, codec
        return 0, None, None

    codec_plan: list[tuple[str, Path]] = [('mp4v', target)]
    if target.suffix.lower() != '.avi':
        codec_plan.append(('XVID', target.with_suffix('.avi')))
    else:
        codec_plan = [('XVID', target)]

    written, final_path, used_codec = _encode_with(codec_plan)
    if written <= 0 or final_path is None or used_codec is None:
        return {
            'ok': False,
            'out_path': str(target),
            'frames_written': 0,
            'fps': fps_val,
            'duration_s': 0.0,
            'width': width,
            'height': height,
            'codec': None,
            'error': 'OpenCV VideoWriter failed for all codecs (mp4v, XVID)',
        }

    return {
        'ok': True,
        'out_path': str(final_path),
        'frames_written': written,
        'fps': fps_val,
        'duration_s': round(written / fps_val, 3),
        'width': width,
        'height': height,
        'codec': used_codec,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog='python -m agent.report.video',
        description='Render a QA session overlay video using OpenCV (no ffmpeg required).',
    )
    parser.add_argument('session_dir', type=Path, help='Session directory containing frames/ and timeline.jsonl')
    parser.add_argument('--out', type=Path, default=None, help='Output video path (.mp4 or .avi)')
    parser.add_argument('--fps', type=float, default=10.0, help='Output frame rate (default: 10.0)')
    parser.add_argument('--max-frames', type=int, default=1800, help='Maximum frames to write (default: 1800)')
    parser.add_argument('--no-overlay', action='store_true', help='Disable top HUD overlay')
    args = parser.parse_args(argv)

    result = render_session_video(
        args.session_dir,
        out_path=args.out,
        fps=args.fps,
        max_frames=args.max_frames,
        overlay=not args.no_overlay,
    )
    sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return 0 if result.get('ok') else 1


if __name__ == '__main__':
    raise SystemExit(main())
