"""Unified offline cross-scene evaluator for Cyberpunk 2077 v5 models & sessions.

CLI usage:
  python -m agent.eval.cp2077_eval_v5 --task summary
  python -m agent.eval.cp2077_eval_v5 --task affordance
  python -m agent.eval.cp2077_eval_v5 --task stuck
  python -m agent.eval.cp2077_eval_v5 --task session --session <session_dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agent.metrics.naturalness_score import score_session_dir
from agent.perception.vision_bus import default_models_dir


def load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', default='cyberpunk2077')
    ap.add_argument('--task', choices=('summary', 'affordance', 'visual_aim', 'stuck', 'session'), default='summary')
    ap.add_argument('--session', default='')
    args = ap.parse_args()

    mdir = default_models_dir(args.game)
    if args.task == 'affordance':
        rep = load_json(mdir / 'v5_affordance_report.json')
        print(json.dumps(rep or {'status': 'not_trained'}, indent=2))
        raise SystemExit(0 if (rep and rep.get('gate_passed')) else 1)
    if args.task == 'visual_aim':
        rep = load_json(mdir / 'v38_visual_aim_report.json')
        ok = bool(rep and float(rep.get('val_presence_auroc', 0)) >= 0.90 and float(rep.get('val_presence_f1', 0)) >= 0.80)
        print(json.dumps({'ckpt': 'visual_enemy_aim_v38.pt', 'gate_passed': ok, 'report': rep}, indent=2))
        raise SystemExit(0 if ok else 1)
    if args.task == 'stuck':
        rep = load_json(mdir / 'v5_stuck_report.json')
        print(json.dumps(rep or {'status': 'not_trained'}, indent=2))
        raise SystemExit(0 if (rep and rep.get('gate_passed')) else 1)
    if args.task == 'session':
        if not args.session:
            raise SystemExit('--session is required')
        print(json.dumps(score_session_dir(Path(args.session)), indent=2))
        return

    aff = load_json(mdir / 'v5_affordance_report.json') or {}
    stk = load_json(mdir / 'v5_stuck_report.json') or {}
    aim = load_json(mdir / 'v38_visual_aim_report.json') or {}
    adp = load_json(mdir / 'active_adapter.json') or {}
    print(json.dumps({
        'backbone': {'adapter': Path(str(adp.get('adapter_path', ''))).name, 'r1_unseen_human': ((adp.get('benchmark') or {}).get('unseen_human_tail') or {}).get('lora_v4')},
        'affordance_v5': {'promoted': aff.get('promoted'), 'gate_passed': aff.get('gate_passed'), 'mean_auroc': (aff.get('holdout_fused') or {}).get('mean_auroc'), 'vision_only_auroc': (aff.get('holdout_vision_only') or {}).get('mean_auroc')},
        'visual_aim_v38': {'auroc': aim.get('val_presence_auroc'), 'f1': aim.get('val_presence_f1'), 'yaw_mae_deg': aim.get('val_yaw_mae_deg')},
        'stuck_v5': {'promoted': stk.get('promoted'), 'gate_passed': stk.get('gate_passed'), 'stuck_auroc': (stk.get('stuck_physical') or {}).get('auroc'), 'false_freeze_auroc': (stk.get('false_freeze') or {}).get('auroc')},
    }, indent=2))


if __name__ == '__main__':
    main()
