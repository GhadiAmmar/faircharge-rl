"""Pareto front: cost vs. unmet energy, coloured by Jain's index, non-dominated points marked.

Owner: C (task C2, C5). Contracts: Team Playbook v2.1, Section 3.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from faircharge.eval import plot_style


def non_dominated(cost, unmet) -> np.ndarray:
    """Boolean mask of the points no other point beats on both axes (lower cost and lower unmet energy).

    A point is dominated if another is at least as good on both and strictly better on one.
    """
    cost, unmet = np.asarray(cost, dtype=float), np.asarray(unmet, dtype=float)
    keep = np.ones(cost.size, dtype=bool)
    for i in range(cost.size):
        better_or_equal = (cost <= cost[i]) & (unmet <= unmet[i])
        strictly_better = (cost < cost[i]) | (unmet < unmet[i])
        keep[i] = not np.any(better_or_equal & strictly_better)
    return keep


def plot_pareto(points: pd.DataFrame, path, title: str = "Cost vs. unmet energy") -> Path:
    """points: one row per point with columns method (a plot_style key), cost_eur_day, unmet_kwh, jain and
    optionally `note` (shown next to the label, e.g. the weights). Saves a PNG and returns its path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = points.reset_index(drop=True)
    mask = non_dominated(points["cost_eur_day"], points["unmet_kwh"])
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    sc = ax.scatter(points["cost_eur_day"], points["unmet_kwh"], c=points["jain"], cmap="viridis", s=70, zorder=3,
                    edgecolors="none", vmin=min(0.9, points["jain"].min()), vmax=1.0)
    ax.scatter(points.loc[mask, "cost_eur_day"], points.loc[mask, "unmet_kwh"], s=190, facecolors="none",
               edgecolors="black", linewidths=1.6, zorder=4, label="non-dominated")
    for method, group in points.groupby("method"):
        if len(group) > 1:                        # a series of weight settings: join its points
            group = group.sort_values("cost_eur_day")
            ax.plot(group["cost_eur_day"], group["unmet_kwh"], zorder=2, linewidth=1.2,
                    **{**plot_style.style(method), "color": plot_style.style(method)["color"]})
    for _, row in points.iterrows():
        text = plot_style.label(row["method"]) + (f" {row['note']}" if "note" in row and pd.notna(row["note"]) else "")
        ax.annotate(text, (row["cost_eur_day"], row["unmet_kwh"]), textcoords="offset points", xytext=(6, 5),
                    fontsize=7)
    fig.colorbar(sc, ax=ax, label="Jain index (final served ratios)")
    ax.set_xlabel("Energy cost (EUR/day)")
    ax.set_ylabel("Unmet energy (kWh/day)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
