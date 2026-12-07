"""CLI clip export for the B5 replay tool.

    python -m faircharge.demo.export_clip --source results/runs/ppo/main/seed3 --scenario 0 \\
        --out results/figures/replay_demo.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

from faircharge.demo.replay_core import export_mp4, make_env, record_day, resolve_policy
from faircharge.eval.methods import scenarios_for
from faircharge.utils import io


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, help="Run folder or rule name (afap|rr|edf|llf|price_llf)")
    p.add_argument("--scenario", type=int, default=0, help="Index into data/scenarios_val.json")
    p.add_argument("--out", type=Path, default=Path("results/figures/replay_demo.mp4"))
    p.add_argument("--duration", type=float, default=20.0, help="Target clip length in seconds (default 20)")
    p.add_argument("--fps", type=float, default=None, help="Override fps; default is n_frames / --duration")
    args = p.parse_args(argv)

    sessions, prices, _ = io.load_data("real")
    policy, mode, run_dir = resolve_policy(args.source)
    env = make_env(run_dir, mode, sessions, prices)
    scenarios, src = scenarios_for("val", sessions, prices)
    scenario = scenarios[args.scenario % len(scenarios)]
    print(f"[replay] source={args.source} mode={mode} scenario[{args.scenario}] from {src}")
    rec = record_day(policy, env, scenario)
    path = export_mp4(rec, args.out, fps=args.fps, duration_s=args.duration)
    s = rec["summary"]
    n = max(1, len(rec["frames"]))
    fps = args.fps if args.fps is not None else n / float(args.duration)
    print(
        f"[replay] wrote {path}  frames={n} fps={fps:.2f} duration≈{n / fps:.1f}s  "
        f"return={s['return']:.3f} unmet={s['unmet_kwh']:.3f} jain={s['jain']:.3f}"
    )
    return path


if __name__ == "__main__":
    main()
