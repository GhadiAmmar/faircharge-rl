"""Equal-budget tuning (Playbook 2.6): draw N configurations, run them in parallel, build the tuning table.

Owner: A (task A3; usable by every member). Contracts: Team Playbook v2.1, Section 3.

    python -m faircharge.rl.tune draw  --algo d3qn          # 1. draw 8 configs from configs/search/d3qn.yaml
    git add configs/algos/tune/d3qn && git commit ...       # 2. commit them BEFORE running (playbook rule)
    python -m faircharge.rl.tune run   --algo d3qn          # 3. 8 x 100k steps, seed 0, in parallel
    python -m faircharge.rl.tune table --algo d3qn          # 4. tuning table + chosen config

Budget (number of configs, steps per config) comes from configs/eval.yaml (budget.tune_configs, tune_steps), the
same for every learning method. Selection: highest validation return, tie-break lower unmet kWh (Playbook 6, A3).

Files:
    configs/search/{algo}.yaml                 search space: key -> list of values ("a.b" = key b inside dict a)
    configs/algos/tune/{algo}/tune_{i}.yaml    the drawn configurations (base config + one combination)
    results/runs/{algo}/tune_{i}/seed0/        the runs (written by the training harness)
    results/tables/tune_{algo}.csv / .md       the tuning table
    configs/algos/{algo}_tuned.yaml            the winning configuration, used for the main seeds and ablations
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from faircharge.utils import io

DRAW_SEED = 0


# ----------------------------------------------------------------------------- paths
def search_path(algo: str) -> Path:
    return io.REPO_ROOT / "configs" / "search" / f"{algo}.yaml"


def base_path(algo: str) -> Path:
    return io.REPO_ROOT / "configs" / "algos" / f"{algo}.yaml"


def tune_dir(algo: str) -> Path:
    return io.REPO_ROOT / "configs" / "algos" / "tune" / algo


def tuned_path(algo: str) -> Path:
    return io.REPO_ROOT / "configs" / "algos" / f"{algo}_tuned.yaml"


def budget() -> dict:
    return (io.load_yaml(io.REPO_ROOT / "configs" / "eval.yaml").get("budget") or {})


# ----------------------------------------------------------------------------- drawing
def set_key(cfg: dict, dotted: str, value) -> None:
    """cfg["a"]["b"] = value for dotted "a.b" (copying the inner dict so the base config is never changed)."""
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d[k] = dict(d.get(k) or {})
        d = d[k]
    d[keys[-1]] = copy.deepcopy(value)


def draw(space: dict, n: int, seed: int = DRAW_SEED) -> list[dict]:
    """n distinct combinations of the search space, drawn uniformly without replacement (deterministic)."""
    keys = list(space)
    grid = list(itertools.product(*(range(len(space[k])) for k in keys)))
    if n > len(grid):
        raise ValueError(f"asked for {n} configs but the search space has only {len(grid)} combinations")
    picks = np.random.default_rng(seed).choice(len(grid), size=n, replace=False)
    return [{k: copy.deepcopy(space[k][grid[p][j]]) for j, k in enumerate(keys)} for p in picks]


def make_configs(algo: str, n: int | None = None, seed: int = DRAW_SEED) -> list[Path]:
    space = io.load_yaml(search_path(algo))
    base = io.load_yaml(base_path(algo))
    n = int(n or budget().get("tune_configs", 8))
    out_dir = tune_dir(algo)
    if out_dir.exists() and any(out_dir.glob("tune_*.yaml")):
        raise SystemExit(f"{out_dir} already has drawn configs; the draw is done once, before tuning starts")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, combo in enumerate(draw(space, n, seed)):
        cfg = copy.deepcopy(base)
        for key, value in combo.items():
            set_key(cfg, key, value)
        path = out_dir / f"tune_{i}.yaml"
        header = (f"# tune_{i}: drawn with seed {seed} from configs/search/{algo}.yaml "
                  f"(python -m faircharge.rl.tune draw --algo {algo}). Do not edit.\n"
                  f"# drawn: {json.dumps(combo)}\n")
        path.write_text(header + yaml.safe_dump(cfg, sort_keys=False))
        paths.append(path)
    return paths


# ----------------------------------------------------------------------------- running
def run_all(algo: str, steps: int | None = None, parallel: int = 4, data: str = "real", overwrite: bool = False,
            threads: int | None = None) -> list[tuple[str, int]]:
    """Runs every drawn config through the training harness, `parallel` at a time. Returns [(tag, exit code)]."""
    configs = sorted(tune_dir(algo).glob("tune_*.yaml"), key=lambda p: int(p.stem.split("_")[1]))
    if not configs:
        raise SystemExit(f"no drawn configs in {tune_dir(algo)}: run `draw` (and commit) first")
    steps = int(steps or budget().get("tune_steps", 100_000))
    threads = threads or max(1, (os.cpu_count() or 2) // max(1, parallel))
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    pending = [(p.stem, p) for p in configs]
    running, results = [], []
    log_dir = io.REPO_ROOT / "results" / "runs" / algo
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[tune] {algo}: {len(pending)} configs x {steps:,} steps, {parallel} at a time, {threads} threads each, "
          f"data={data}")
    start = time.time()
    while pending or running:
        while pending and len(running) < parallel:
            tag, path = pending.pop(0)
            cmd = [sys.executable, "-m", "faircharge.rl.train", "--algo", algo, "--tag", tag, "--seed", "0",
                   "--config", str(path), "--steps", str(steps), "--data", data]
            if overwrite:
                cmd.append("--overwrite")
            out = open(log_dir / f"{tag}.console.log", "w", encoding="utf-8")
            running.append((tag, subprocess.Popen(cmd, cwd=io.REPO_ROOT, env=env, stdout=out,
                                                  stderr=subprocess.STDOUT), out))
            print(f"[tune] started {tag}", flush=True)
        time.sleep(2)
        for item in list(running):
            tag, proc, out = item
            if proc.poll() is not None:
                out.close()
                running.remove(item)
                results.append((tag, proc.returncode))
                status = "done" if proc.returncode == 0 else f"FAILED (exit {proc.returncode}, see {tag}.console.log)"
                print(f"[tune] {tag} {status}  ({(time.time() - start) / 60:.1f} min)", flush=True)
    return results


# ----------------------------------------------------------------------------- table
def _drawn(path: Path) -> dict:
    for line in path.read_text().splitlines():
        if line.startswith("# drawn: "):
            return json.loads(line[len("# drawn: "):])
    return {}


def build_table(algo: str, results_root: Path | None = None) -> pd.DataFrame:
    root = Path(results_root or io.REPO_ROOT / "results" / "runs") / algo
    rows = []
    for path in sorted(tune_dir(algo).glob("tune_*.yaml"), key=lambda p: int(p.stem.split("_")[1])):
        tag = path.stem
        summary_path = root / tag / "seed0" / "val_summary.json"
        row = {"tag": tag, **{k: json.dumps(v) if isinstance(v, (dict, list)) else v
                              for k, v in _drawn(path).items()}}
        if not summary_path.exists():
            rows.append({**row, "status": "missing"})
            continue
        s = json.loads(summary_path.read_text())
        run_cfg = io.load_yaml(summary_path.parent / "config.yaml") if (summary_path.parent / "config.yaml").exists() else {}
        status = "ok"
        if s.get("evaluator") != "eval.evaluate":
            status = "not scored by eval.evaluate"
        elif run_cfg.get("data_source") == "fixture":
            status = "fixture data"
        rows.append({**row, "status": status, "val_return": s.get("val_return"), "unmet_kwh": s.get("val_unmet_kwh"),
                     "cost_eur_day": s.get("val_cost_eur"), "jain": s.get("val_jain"),
                     "best_env_step": s.get("best_env_step"), "env_steps": s.get("env_steps"),
                     "wallclock_min": s.get("wallclock_min"), "data_source": run_cfg.get("data_source"),
                     "git_hash": run_cfg.get("git_hash")})
    table = pd.DataFrame(rows)
    if "val_return" in table:
        ok = table["status"] == "ok"
        table["rank"] = np.nan
        order = table[ok].sort_values(["val_return", "unmet_kwh"], ascending=[False, True]).index
        table.loc[order, "rank"] = np.arange(1, len(order) + 1)
    return table


def write_table(algo: str, table: pd.DataFrame) -> Path:
    tables = io.REPO_ROOT / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    table.to_csv(tables / f"tune_{algo}.csv", index=False)
    cols = [c for c in table.columns if c not in ("git_hash", "env_steps")]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in table.sort_values("rank", na_position="last").iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append("" if pd.isna(v) else f"{v:.3f}" if isinstance(v, float) and c != "rank" else
                         str(int(v)) if c == "rank" else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    (tables / f"tune_{algo}.md").write_text("\n".join(lines) + "\n")
    return tables / f"tune_{algo}.csv"


def choose(algo: str, table: pd.DataFrame) -> Path:
    """Copies the winning drawn config to configs/algos/{algo}_tuned.yaml (used for main seeds and ablations)."""
    ok = table[table["status"] == "ok"]
    if len(ok) < len(table):
        print(f"[tune] WARNING: {len(table) - len(ok)} of {len(table)} configs are not usable: "
              f"{dict(table.loc[table['status'] != 'ok', ['tag', 'status']].values)}")
    if ok.empty:
        raise SystemExit("no usable tuning run: nothing to choose from")
    best = ok.sort_values(["val_return", "unmet_kwh"], ascending=[False, True]).iloc[0]
    src = tune_dir(algo) / f"{best['tag']}.yaml"
    body = "\n".join(line for line in src.read_text().splitlines() if not line.startswith("#"))
    header = (f"# Chosen by `python -m faircharge.rl.tune table --algo {algo}`: {best['tag']} "
              f"(val_return {best['val_return']:.3f}, unmet {best['unmet_kwh']:.2f} kWh; "
              f"table results/tables/tune_{algo}.csv). Do not edit by hand.\n")
    tuned_path(algo).write_text(header + body + "\n")
    return tuned_path(algo)


# ----------------------------------------------------------------------------- command line
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw", help="draw the configs (once, before tuning)")
    d.add_argument("--algo", required=True)
    d.add_argument("--n", type=int, default=None)
    d.add_argument("--seed", type=int, default=DRAW_SEED)
    r = sub.add_parser("run", help="run every drawn config through the harness")
    r.add_argument("--algo", required=True)
    r.add_argument("--steps", type=int, default=None)
    r.add_argument("--parallel", type=int, default=4)
    r.add_argument("--threads", type=int, default=None, help="torch threads per run (default: cores / parallel)")
    r.add_argument("--data", default="real", choices=io.DATA_SOURCES)
    r.add_argument("--overwrite", action="store_true")
    t = sub.add_parser("table", help="tuning table + chosen config")
    t.add_argument("--algo", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "draw":
        for p in make_configs(args.algo, args.n, args.seed):
            print(f"[tune] wrote {p.relative_to(io.REPO_ROOT)}: {_drawn(p)}")
        print("[tune] commit these files before running `run` (the draw must precede tuning).")
    elif args.cmd == "run":
        results = run_all(args.algo, args.steps, args.parallel, args.data, args.overwrite, args.threads)
        failed = [t for t, code in results if code != 0]
        print(f"[tune] finished: {len(results) - len(failed)} ok, {len(failed)} failed {failed or ''}")
    else:
        table = build_table(args.algo)
        path = write_table(args.algo, table)
        shown = [c for c in ("rank", "tag", "val_return", "unmet_kwh", "cost_eur_day", "jain", "status")
                 if c in table]
        print(table.sort_values("rank", na_position="last")[shown].to_string(index=False))
        print(f"[tune] wrote {path.relative_to(io.REPO_ROOT)} and .md")
        print(f"[tune] chosen config -> {choose(args.algo, table).relative_to(io.REPO_ROOT)}")


if __name__ == "__main__":
    main()
