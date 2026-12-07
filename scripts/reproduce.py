"""One-command reproduction of the committed results, without training and without an ACN token.

Owner: C (task C8). Contracts: Team Playbook v2.1, Sections 2.6 and 3.

    python scripts/reproduce.py --quick          # fresh clone, under 15 minutes on a laptop (Windows, macOS, Linux)
    python scripts/reproduce.py                  # full: every validation scenario (about 10-30 minutes)
    bash scripts/reproduce.sh --quick            # the same, through the shell wrapper

What it does, in order (each step prints PASS or FAIL and the run ends with a report):
  1. setup     Python and package versions; the committed data (data/sessions.parquet, data/prices.parquet,
               data/scenarios_val.json) loads as the real data. No ACN token and no download is needed.
  2. tests     python -m pytest -q (skip with --skip-tests).
  3. replay    scripts/run_test.py --val-dry-run N: every frozen checkpoint in results/frozen_for_test.yaml, the
               five rules, MPC, the LP oracle and the pref-SAC grid play the first N VALIDATION scenarios
               (--quick: N = 30, full: all 450). Each per-scenario result must equal the committed
               validation result of the same scenario, up to --tol (default 1e-4: the float32 policy networks
               differ by up to about 2e-5 between machines and library builds; tables report 2 decimals).
  4. tables    scripts/compare.py --split val and --split test rebuild the main tables, the paired tests and the
               Pareto figures from a copy of the committed result files; the rebuilt main_{split}.csv and
               paired_{split}.csv must equal the committed ones in results/tables/.

The test-once rule (Playbook 2.6) holds: nothing here plays a test day. The test tables are rebuilt only from the
committed result files of the single test run (C6). Everything is written under --out (default reproduce_out/,
git-ignored); results/ is never changed. Training is not repeated: the README gives one train command per method.
Exit code 0 only if every step passed. The report is --out/reproduce_report.md.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # works without `pip install -e .` too
from faircharge.utils import io  # noqa: E402

ROOT = io.REPO_ROOT
RESULTS = ROOT / "results"
SCRIPTS = ROOT / "scripts"
SCENARIO_KEY = ["day", "thin_seed", "price_day"]
QUICK_N = 30
TABLES_CHECKED = ("main_{split}.csv", "paired_{split}.csv")
MARKER = ".reproduce_out"            # written into --out; only a folder holding it is ever deleted
LP_STEMS = ("mpc_", "oracle_")      # result files of the linear-programming methods (D)
LP_REL = 0.01                       # their scenario means may move this much with another SciPy (HiGHS) version
LP_EXACT_SCIPY = "1.18.1"           # the SciPy that reproduces the committed LP results exactly


class Report:
    def __init__(self, out: Path):
        self.out, self.steps, self.lines = out, [], []

    def step(self, name: str, ok: bool, detail: str, minutes: float) -> None:
        self.steps.append((name, ok, detail, minutes))
        print(f"[reproduce] {'PASS' if ok else 'FAIL'}  {name:8s} {detail}  ({minutes:.1f} min)", flush=True)

    def add(self, text: str) -> None:
        self.lines.append(text)

    def write(self, header: dict) -> Path:
        md = ["# Reproduction report", ""]
        md += [f"- {k}: {v}" for k, v in header.items()]
        md += ["", "| step | result | detail | minutes |", "|---|---|---|---|"]
        md += [f"| {n} | {'PASS' if ok else 'FAIL'} | {d} | {m:.1f} |" for n, ok, d, m in self.steps]
        md += ["", *self.lines, ""]
        path = self.out / "reproduce_report.md"
        path.write_text("\n".join(md), encoding="utf-8")
        return path


def run(cmd: list[str], log: Path) -> int:
    """Run a command from the repo root, echo its output and keep it in a log file."""
    print(f"[reproduce] $ {' '.join(cmd)}", flush=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]),
               PYTHONIOENCODING="utf-8")
    with open(log, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            f.write(line)
            if not line.startswith("  ok "):          # the replay prints one line per job: keep the console short
                print("    " + line.rstrip(), flush=True)
        return proc.wait()


# ----------------------------------------------------------------------------- 1. setup
def versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "pandas", "scipy", "torch", "stable_baselines3", "sb3_contrib", "gymnasium", "sklearn"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            out[mod] = None
    return out


def check_setup() -> tuple[bool, str, dict]:
    v = versions()
    missing = [m for m, ver in v.items() if ver is None]
    problems = [f"missing packages: {', '.join(missing)} (pip install -e \".[rl,dev]\")"] if missing else []
    for f in ("data/sessions.parquet", "data/prices.parquet", "data/scenarios_val.json",
              "results/frozen_for_test.yaml"):
        if not (ROOT / f).exists():
            problems.append(f"missing {f}")
    if not problems:
        _, _, source = io.load_data("real")
        if source != "real":
            problems.append(f"data source is {source!r}, not the committed real data")
    detail = "; ".join(problems) or (f"python {v['python']}, torch {v['torch']}, sb3 {v['stable_baselines3']}, "
                                     f"sklearn {v['sklearn']}; committed real data, no ACN token used")
    return not problems, detail, v


# ----------------------------------------------------------------------------- 3. replay
def compare_frames(new: pd.DataFrame, old: pd.DataFrame, tol: float) -> tuple[bool, float, str]:
    """New per-scenario rows against the committed rows of the same scenarios: largest relative difference."""
    old = old.astype({k: str for k in SCENARIO_KEY if k in old})
    new = new.astype({k: str for k in SCENARIO_KEY if k in new})
    merged = new.merge(old, on=SCENARIO_KEY, how="left", suffixes=("", "_old"), indicator=True)
    if (merged["_merge"] != "both").any():
        return False, float("nan"), "scenario missing from the committed file"
    worst, col_worst = 0.0, ""
    for col in new.columns:
        if col in SCENARIO_KEY or f"{col}_old" not in merged or not np.issubdtype(new[col].dtype, np.number):
            continue
        a, b = merged[col].to_numpy(float), merged[f"{col}_old"].to_numpy(float)
        diff = np.abs(a - b) / np.maximum(1.0, np.abs(b))
        diff = np.where(np.isnan(a) & np.isnan(b), 0.0, diff)
        d = float(np.nanmax(diff)) if len(diff) else 0.0
        if np.isnan(diff).any():
            d = float("inf")
        if d > worst:
            worst, col_worst = d, col
    return worst <= tol, worst, col_worst


def solver_close(new: pd.DataFrame, old: pd.DataFrame) -> bool:
    """LP results: scenario means of return, cost, unmet energy and Jain within LP_REL of the committed means."""
    keys = new[SCENARIO_KEY].astype(str)
    old = old.astype({k: str for k in SCENARIO_KEY}).merge(keys, on=SCENARIO_KEY)
    if len(old) != len(new):
        return False
    for col in ("return", "cost_eur_day", "unmet_kwh", "jain"):
        a, b = float(new[col].mean()), float(old[col].mean())
        if abs(a - b) > LP_REL * max(1.0, abs(b)):
            return False
    return True


def check_replay(replay: Path, n: int | None, tol: float, report: Report) -> tuple[bool, str]:
    record = json.loads((replay / "val" / "test_run.json").read_text())
    if record.get("status") != "done":
        return False, f"run_test.py status {record.get('status')}, failed jobs: {record.get('failed')}"
    files = sorted(p for p in replay.rglob("*_per_scenario.parquet") if "percar" not in p.parts)
    rows, bad, near = [], [], []
    for new_file in files:
        rel = new_file.relative_to(replay)
        old_file = RESULTS / rel
        if not old_file.exists():
            rows.append((rel.as_posix(), "no committed file", "", False))
            bad.append(rel.as_posix())
            continue
        new_df, old_df = pd.read_parquet(new_file), pd.read_parquet(old_file)
        ok, worst, col = compare_frames(new_df, old_df, tol)
        if not ok and rel.name.startswith(LP_STEMS) and solver_close(new_df, old_df):
            near.append(rel.as_posix())
            rows.append((rel.as_posix(), f"{worst:.1e}", col, "near (LP solver)"))
            continue
        rows.append((rel.as_posix(), f"{worst:.1e}", col, ok))
        if not ok:
            bad.append(rel.as_posix())
    expected = record.get("n_jobs")
    if expected is not None and len(files) != expected:
        bad.append(f"{len(files)} result files for {expected} jobs")
    report.add(f"## Replay: {len(files)} results on {record.get('n_scenarios')} validation scenarios "
               f"(largest relative difference to the committed file, tolerance {tol:g})")
    report.add("")
    report.add("| result file | max rel. diff | column | match |")
    report.add("|---|---|---|---|")
    report.add("\n".join(f"| {f} | {d} | {c} | {ok if isinstance(ok, str) else ('yes' if ok else 'NO')} |"
                          for f, d, c, ok in rows))
    report.add("")
    detail = (f"{len(files) - len(bad)}/{len(files)} results (every frozen checkpoint, rule, MPC, oracle, pref-SAC "
              f"grid) equal the committed validation numbers on {record.get('n_scenarios')} scenarios")
    if near:
        detail = detail.replace(f"{len(files) - len(bad)}/", f"{len(files) - len(bad) - len(near)}/", 1)
        detail += (f"; {len(near)} LP results (MPC, oracle) within {LP_REL:.0%} only: SciPy {versions()['scipy']} "
                   f"picks another of several equally good LP solutions (exact with SciPy {LP_EXACT_SCIPY})")
        report.add(f"LP note: MPC and the oracle solve linear programs with SciPy's HiGHS. When several schedules are "
                   f"equally optimal, another SciPy version can return another one: the day's cost, unmet energy "
                   f"and Jain index stay the same for the oracle, but the per-step reward path (and MPC's later "
                   f"re-plans) change slightly. These {len(near)} files match on scenario means within "
                   f"{LP_REL:.0%}; with SciPy {LP_EXACT_SCIPY} they match exactly.")
        report.add("")
    if bad:
        detail += f"; differ: {', '.join(bad[:6])}{' ...' if len(bad) > 6 else ''}"
    return not bad, detail


# ----------------------------------------------------------------------------- 4. tables
def copy_results(dest: Path) -> None:
    """Copy the committed result files that compare.py reads (no checkpoints) to dest/results."""
    if dest.exists():
        shutil.rmtree(dest)
    for split in ("val", "test"):
        src = RESULTS / split
        for f in src.rglob("*"):
            if f.is_file() and f.suffix in (".json", ".parquet") and "percar" not in f.relative_to(src).parts:
                target = dest / split / f.relative_to(src)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, target)
    for f in RESULTS.glob("runs/*/*/seed*/*"):
        if f.name in ("config.yaml", "val_summary.json", "val_per_scenario.parquet", "test_summary.json",
                      "test_per_scenario.parquet"):
            target = dest / f.relative_to(RESULTS)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)


def same_table(new: Path, old: Path, tol: float) -> tuple[bool, str]:
    a, b = pd.read_csv(new), pd.read_csv(old)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False, f"shape {a.shape} vs committed {b.shape}"
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            x, y = a[col].to_numpy(float), b[col].to_numpy(float)
            both_nan = np.isnan(x) & np.isnan(y)
            if not np.all(both_nan | (np.abs(x - y) <= tol * np.maximum(1.0, np.abs(y)))):
                return False, f"column {col} differs"
        elif not a[col].astype(str).equals(b[col].astype(str)):
            return False, f"column {col} differs"
    return True, "equal"


def check_tables(work: Path, tol: float, report: Report, logs: Path) -> tuple[bool, str]:
    copy_results(work / "results")
    bad, checked = [], []
    for split in ("val", "test"):
        if run([sys.executable, str(SCRIPTS / "compare.py"), "--split", split, "--results", str(work / "results")],
               logs / f"compare_{split}.log") != 0:
            bad.append(f"compare.py --split {split} failed (see logs/compare_{split}.log)")
            continue
        for name in TABLES_CHECKED:
            name = name.format(split=split)
            old = RESULTS / "tables" / name
            if not old.exists():
                continue
            ok, why = same_table(work / "results" / "tables" / name, old, tol)
            checked.append(name)
            report.add(f"- tables/{name}: {'equal to the committed table' if ok else why}")
            if not ok:
                bad.append(f"{name}: {why}")
    report.add(f"- rebuilt figures: {', '.join(p.name for p in sorted((work / 'results' / 'figures').glob('*.png')))}")
    report.add("")
    detail = f"{len(checked) - len(bad)}/{len(checked)} rebuilt tables equal the committed ones" + (
        f"; {'; '.join(bad)}" if bad else "")
    return not bad and bool(checked), detail


# ----------------------------------------------------------------------------- command line
def prepare_out(path: Path) -> Path:
    """Empty the scratch folder, but only one that this script made (it holds MARKER) or an empty one.

    Never the repo, a folder that contains the repo, or anything inside results/; never a folder with other files,
    so a mistyped --out (".", "..", "src") cannot delete work.
    """
    out, root = path.resolve(), ROOT.resolve()
    if out == root or out in root.parents:
        raise SystemExit(f"[reproduce] --out {out} is the repository or a folder above it: choose a new folder")
    if out == RESULTS.resolve() or RESULTS.resolve() in out.parents:
        raise SystemExit("[reproduce] --out must be outside results/")
    if out.exists():
        if not out.is_dir():
            raise SystemExit(f"[reproduce] --out {out} is a file")
        if (out / MARKER).is_file():
            shutil.rmtree(out)                       # an earlier reproduce output: safe to replace
        elif any(out.iterdir()):
            raise SystemExit(f"[reproduce] --out {out} is not empty and was not made by reproduce.py: "
                             f"choose a new or empty folder")
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("Made by scripts/reproduce.py; the whole folder is replaced on the next run.\n")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help=f"replay {QUICK_N} validation scenarios (under 15 minutes)")
    ap.add_argument("--n", type=int, help=f"validation scenarios to replay (default: {QUICK_N} with --quick, else all)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="parallel processes")
    ap.add_argument("--out", default=str(ROOT / "reproduce_out"), help="scratch folder (never results/)")
    ap.add_argument("--tol", type=float, default=1e-4,
                    help="largest allowed difference, relative to max(1, |committed value|); float32 policy networks "
                         "differ by up to about 2e-5 between machines")
    ap.add_argument("--skip-tests", action="store_true", help="do not run pytest")
    args = ap.parse_args(argv)

    out = prepare_out(Path(args.out))
    logs = out / "logs"
    logs.mkdir(parents=True)
    scen_file = ROOT / "data" / "scenarios_val.json"
    n_all = len(json.loads(scen_file.read_text())["scenarios"]) if scen_file.exists() else QUICK_N
    n = min(args.n or (QUICK_N if args.quick else n_all), n_all)
    report = Report(out)
    t_all = time.time()
    print(f"[reproduce] {'quick' if args.quick else 'full'} reproduction, {args.jobs} workers, output in {out}")

    t = time.time()
    ok, detail, vers = check_setup()
    report.step("setup", ok, detail, (time.time() - t) / 60)
    if ok:
        if not args.skip_tests:
            t = time.time()
            code = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], logs / "pytest.log")
            report.step("tests", code == 0, "pytest passed" if code == 0 else "pytest failed (see logs/pytest.log)",
                        (time.time() - t) / 60)
        t = time.time()
        cmd = [sys.executable, str(SCRIPTS / "run_test.py"), "--val-dry-run", str(n),
               "--out", str(out / "replay"), "--jobs", str(args.jobs)]
        code = run(cmd, logs / "replay.log")
        ok, detail = (check_replay(out / "replay", n, args.tol, report) if (out / "replay" / "val" / "test_run.json")
                      .exists() else (False, "run_test.py did not start (see logs/replay.log)"))
        if code != 0 and ok:
            ok, detail = False, f"run_test.py exit code {code} (see logs/replay.log)"
        report.step("replay", ok, detail, (time.time() - t) / 60)
        t = time.time()
        ok, detail = check_tables(out / "tables", args.tol, report, logs)
        report.step("tables", ok, detail, (time.time() - t) / 60)

    passed = all(s[1] for s in report.steps)
    minutes = (time.time() - t_all) / 60
    path = report.write({"mode": "quick" if args.quick else "full", "validation scenarios replayed": n,
                         "commit": io.git_hash(), "finished (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "total minutes": f"{minutes:.1f}", "workers": args.jobs,
                         "result": "PASS" if passed else "FAIL", "versions": json.dumps(vers)})
    print(f"[reproduce] {'PASS' if passed else 'FAIL'}: {sum(s[1] for s in report.steps)}/{len(report.steps)} steps "
          f"in {minutes:.1f} min. Report: {path}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
