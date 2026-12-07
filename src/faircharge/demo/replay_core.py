"""Record and render a single validation day for the B5 replay tool.

Owner: B (task B5). Contracts: Team Playbook v2.1, Section 3.

Reads only the episode step infos + ev_table() snapshots; does not retrain. Policies come from a run folder
(registry.load_policy) or a named rule baseline.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from faircharge.env import obs as O
from faircharge.env.fairness import jain
from faircharge.utils import io

PolicyFn = Callable[[np.ndarray, Any], np.ndarray]


def resolve_policy(source: str) -> tuple[PolicyFn, str, Path | None]:
    """source is a run folder path, or a rule name (afap|rr|edf|llf|price_llf)."""
    from faircharge.baselines import rules
    from faircharge.eval.methods import env_config_of_run, load_run_config
    from faircharge.rl.registry import load_policy

    rules_map = rules.configured_rules()
    key = source.strip().lower()
    if key in rules_map:
        # Round-robin returns 16 slot powers and must run in power mode (rules.action_mode_of).
        return rules_map[key], rules.action_mode_of(key), None
    run = Path(source)
    if not run.is_absolute():
        run = io.REPO_ROOT / run
    cfg = load_run_config(run)
    return load_policy(run), cfg.get("action_mode", "priority"), run


def make_env(run_dir: Path | None, action_mode: str, sessions=None, prices=None):
    from faircharge.env.ev_env import EVChargeEnv
    from faircharge.eval.methods import env_config_of_run, repo_config

    if sessions is None or prices is None:
        sessions, prices, _ = io.load_data("real")
    cfg = env_config_of_run(run_dir) if run_dir is not None else repo_config()
    return EVChargeEnv(cfg, sessions, prices, "val", action_mode=action_mode)


def record_day(policy: PolicyFn, env, scenario: dict) -> dict[str, Any]:
    """Play one scenario; return arrays keyed for plotting/export."""
    weights = (env.cfg.w_c, env.cfg.w_u, env.cfg.w_f)
    obs, info0 = env.reset(options={"scenario": scenario, "weights": weights})
    T, N = env.cfg.steps_per_day, env.cfg.n_ports
    price = np.asarray(env._price, dtype=float).copy()
    frames = []
    cost = energy = ret = 0.0
    for t in range(T):
        table = env.ev_table().copy()
        action = policy(obs, env)
        obs, r, done, _, step = env.step(action)
        cost += float(step["cost_eur"])
        energy += float(step["energy_kwh"])
        ret += float(r)
        power = np.asarray(step["power_kw"], dtype=float)
        ports = np.asarray(step["slot_ids"], dtype=int)
        port_power = np.zeros(N)
        port_delivered = np.zeros(N)
        port_req = np.zeros(N)
        port_laxity = np.full(N, np.nan)
        for slot in range(N):
            port = int(ports[slot])
            if port < 0:
                continue
            port_power[port] = power[slot]
            port_delivered[port] = table[slot, O.DELIVERED_KWH]
            port_req[port] = table[slot, O.REQ_KWH]
            port_laxity[port] = table[slot, O.LAXITY_H]
        frames.append({
            "t": t,
            "price": float(price[t]),
            "cost_cum": cost,
            "energy_cum": energy,
            "return_cum": ret,
            "jain_t": float(step["jain_t"]),
            "station_kw": float(power.sum()),
            "port_power": port_power,
            "port_delivered": port_delivered,
            "port_req": port_req,
            "port_laxity": port_laxity,
            "blocked": int(step.get("blocked", 0)),
        })
        if done:
            break
    log = env.episode_log()
    admitted = log[~log["blocked"]] if "blocked" in log.columns else log
    return {
        "scenario": {"day": info0["day"], "thin_seed": info0["thin_seed"], "price_day": info0["price_day"]},
        "price": price,
        "frames": frames,
        "summary": {
            "cost_eur": cost,
            "energy_kwh": energy,
            "return": ret,
            "jain": float(jain(admitted["served_ratio"].to_numpy())) if len(admitted) else 1.0,
            "unmet_kwh": float((admitted["req_kwh"] - admitted["delivered_kwh"]).sum()) if len(admitted) else 0.0,
            "blocked": int(log["blocked"].sum()) if "blocked" in log.columns else 0,
            "n_steps": len(frames),
        },
        "episode_log": log,
    }


def pick_scenario(index: int = 0) -> dict:
    cases = io.load_scenarios("val", allow_test=False)
    if not cases:
        raise FileNotFoundError("data/scenarios_val.json missing or empty")
    return cases[int(index) % len(cases)]


def render_frame(rec: dict, t: int, ax_ports, ax_power, ax_price):
    """Draw one timestep onto three matplotlib axes (ports / power strip / price)."""
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors

    fr = rec["frames"][t]
    N = len(fr["port_power"])
    delivered, req = fr["port_delivered"], fr["port_req"]
    frac = np.divide(delivered, np.maximum(req, 1e-9), out=np.zeros(N), where=req > 1e-9)
    lax = fr["port_laxity"]
    # colour by laxity when occupied
    norm = mcolors.Normalize(vmin=-1.0, vmax=6.0)
    colors = []
    for i in range(N):
        if req[i] <= 0:
            colors.append("#E5E5E5")
        else:
            colors.append(cm.viridis(norm(0.0 if np.isnan(lax[i]) else lax[i])))
    ax_ports.clear()
    ax_ports.barh(np.arange(N), frac, color=colors, edgecolor="#333333", linewidth=0.4)
    ax_ports.set_xlim(0, 1.05)
    ax_ports.set_ylim(-0.5, N - 0.5)
    ax_ports.set_yticks(np.arange(N))
    ax_ports.set_yticklabels([f"P{i}" for i in range(N)], fontsize=7)
    ax_ports.set_xlabel("Delivered / requested")
    ax_ports.set_title(f"Ports  t={t}  Jain_t={fr['jain_t']:.3f}")
    ax_ports.invert_yaxis()

    ax_power.clear()
    ax_power.bar(np.arange(N), fr["port_power"], color="#007A5A")
    ax_power.set_ylim(0, 7.5)
    ax_power.set_ylabel("kW")
    ax_power.set_title(f"Allocation  station={fr['station_kw']:.1f} kW")
    ax_power.set_xticks([])

    ax_price.clear()
    price = rec["price"]
    ax_price.plot(np.arange(len(price)), price, color="#4D4D4D", linewidth=1.2)
    ax_price.axvline(t, color="#D55E00", linewidth=1.5)
    ax_price.set_xlabel("Step")
    ax_price.set_ylabel("EUR/kWh")
    ax_price.set_title(f"Price  cost={fr['cost_cum']:.2f} EUR  unmet so far in summary at end")


def export_mp4(
    rec: dict,
    out_path: Path,
    fps: float | None = None,
    dpi: int = 120,
    duration_s: float = 20.0,
) -> Path:
    """Write an MP4 (or GIF fallback) for the recorded day.

    Default duration is 20 s (playbook demo). Pass fps to override; otherwise
    fps = n_frames / duration_s (96 steps → 4.8 fps → 20 s).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, len(rec["frames"]))
    if fps is None:
        fps = n / float(duration_s)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)

    def update(t):
        render_frame(rec, t, axes[0], axes[1], axes[2])
        fig.suptitle(
            f"day={rec['scenario']['day']}  thin={rec['scenario']['thin_seed']}  "
            f"price_day={rec['scenario']['price_day']}  "
            f"return={rec['summary']['return']:.2f}  unmet={rec['summary']['unmet_kwh']:.2f} kWh",
            fontsize=9,
        )
        return axes

    anim = animation.FuncAnimation(fig, update, frames=n, interval=1000 / fps, blit=False)
    try:
        anim.save(out_path, writer="ffmpeg", fps=fps, dpi=dpi)
    except Exception:
        gif = out_path.with_suffix(".gif")
        anim.save(gif, writer="pillow", fps=fps, dpi=dpi)
        plt.close(fig)
        return gif
    plt.close(fig)
    return out_path
