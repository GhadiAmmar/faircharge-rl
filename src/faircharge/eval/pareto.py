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


def _merge_coincident(points: pd.DataFrame) -> pd.DataFrame:
    """One row per method and position: weight settings that land on the same point share one label.

    The LP oracle serves every car at the cheapest price whatever the weights, so its nine grid points coincide;
    they are drawn once as "LP oracle (all weights)" instead of nine overlapping labels.
    """
    pts = points.copy()
    pts["note"] = pts["note"].fillna("") if "note" in pts else ""
    pts["_x"], pts["_y"] = pts["cost_eur_day"].round(3), pts["unmet_kwh"].round(3)
    rows = []
    for (method, _, _), g in pts.groupby(["method", "_x", "_y"], sort=False):
        rec = g.iloc[0].to_dict()
        rec["_nd"] = bool(g["_nd"].any()) if "_nd" in g else False
        notes = [n for n in g["note"] if n]
        n_method = int((pts["method"] == method).sum())
        if len(g) > 1 and len(g) == n_method:
            rec["note"] = "(all weights)"
        elif len(g) > 1:
            rec["note"] = "/".join(notes) if notes else ""
        rows.append(rec)
    return pd.DataFrame(rows).drop(columns=["_x", "_y"])


def _place_labels(ax, labels) -> None:
    """Annotate each point at the first of a few offsets whose text box does not overlap an earlier one.

    A small greedy placer (no extra library); when every offset collides a thin leader line points to the dot.
    """
    from matplotlib.transforms import Bbox

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    offsets = [(6, 0), (-6, 0), (6, 9), (-6, 9), (6, -9), (-6, -9)]
    for r in (20, 32, 46, 62, 80):                # then rings of growing radius, with a leader line
        offsets += [(round(r * np.cos(a)), round(r * np.sin(a))) for a in np.deg2rad(np.arange(15, 360, 30))]
    placed = []
    pts = ax.transData.transform([(x, y) for _, x, y, _ in labels]) if labels else []
    dots = [Bbox.from_bounds(px - 7, py - 7, 14, 14) for px, py in pts]   # keep labels off the dots
    for text, x, y, kw in sorted(labels, key=lambda t: -t[3].get("fontsize", 0)):
        chosen = None
        for dx, dy in offsets:
            ha = "left" if dx >= 0 else "right"
            ann = ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, va="center", **kw)
            box = ann.get_window_extent(renderer).expanded(1.05, 1.15)    # measured without a leader line
            frame = ax.get_window_extent(renderer)
            inside = frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0 and box.y1 <= frame.y1
            if inside and not any(box.overlaps(b) for b in placed + dots):
                if abs(dx) > 6 or abs(dy) > 9:     # away from its dot: a thin leader line says which dot
                    ann.remove()
                    ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, va="center",
                                arrowprops={"arrowstyle": "-", "lw": 0.4, "color": "grey", "shrinkB": 3}, **kw)
                chosen = box
                break
            ann.remove()
        if chosen is None:                        # crowded: last offset with a leader line
            dx, dy = offsets[-1]
            ann = ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy), ha="right",
                              va="center", arrowprops={"arrowstyle": "-", "lw": 0.4, "color": "grey"}, **kw)
            chosen = ann.get_window_extent(renderer)
        placed.append(chosen)


def _draw(ax, points: pd.DataFrame, mask: np.ndarray, vmin: float, label_grid: bool, lims=None, skip=None):
    sc = ax.scatter(points["cost_eur_day"], points["unmet_kwh"], c=points["jain"], cmap="viridis", s=60, zorder=3,
                    edgecolors="none", vmin=vmin, vmax=1.0)
    ax.scatter(points.loc[mask, "cost_eur_day"], points.loc[mask, "unmet_kwh"], s=170, facecolors="none",
               edgecolors="black", linewidths=1.5, zorder=4, label="non-dominated")
    for method, group in points.groupby("method"):
        if len(group) > 1:                        # a series of weight settings: join its points
            group = group.sort_values("cost_eur_day")
            ax.plot(group["cost_eur_day"], group["unmet_kwh"], zorder=2, linewidth=1.2, **plot_style.style(method))
    if lims is not None:                          # limits first, so labels are placed in the final coordinates
        ax.set_xlim(*lims[0])
        ax.set_ylim(*lims[1])
    labels = []                                   # (text, x, y, kwargs) placed together so they do not overlap
    for method, group in (points if skip is None else points[~skip]).groupby("method"):
        series = len(group) > 1
        for _, row in group.iterrows():
            note = row.get("note") or ""
            if series and not label_grid:
                continue
            text = (note if series and note and note != "(all weights)" else
                    plot_style.label(method) + (f" {note}" if note else ""))
            labels.append((text, row["cost_eur_day"], row["unmet_kwh"], {"fontsize": 6.5}))
        if series:                                # name the series once, at its highest-unmet end
            end = group.loc[group["unmet_kwh"].idxmax()]
            labels.append((plot_style.label(method) + " (weight grid)", end["cost_eur_day"], end["unmet_kwh"],
                           {"fontsize": 7.5, "fontweight": "bold", "color": plot_style.style(method)["color"]}))
    ax._pareto_labels = labels                    # placed by plot_pareto once the layout is final
    ax.set_xlabel("Energy cost (EUR/day)")
    ax.set_ylabel("Unmet energy (kWh/day)")
    ax.grid(alpha=0.3)
    return sc


def plot_pareto(points: pd.DataFrame, path, title: str = "Cost vs. unmet energy", zoom=None) -> Path:
    """points: one row per point with columns method (a plot_style key), cost_eur_day, unmet_kwh, jain and
    optionally `note` (shown next to the label, e.g. the weights). Saves a PNG and returns its path.

    Non-dominated points are computed over all points before coincident ones are merged. zoom: None (one panel),
    or a list of method keys: a second panel then shows only the box around those methods' points, where the
    learned methods, the rules and the oracle sit close together, with every weight setting labelled.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = points.reset_index(drop=True)
    if "note" not in points:
        points["note"] = ""
    points["_nd"] = non_dominated(points["cost_eur_day"], points["unmet_kwh"])
    merged = _merge_coincident(points)
    mask = merged["_nd"].to_numpy(dtype=bool)
    vmin = min(0.9, float(points["jain"].min()))
    box = merged[merged["method"].isin(zoom)] if zoom else merged.iloc[:0]
    if len(box):
        fig, (ax, axz) = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={"width_ratios": [1, 1.6]})
    else:
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
    inside = None
    if len(box):
        dx = (box["cost_eur_day"].max() - box["cost_eur_day"].min()) * 0.08 or 0.05
        dy = (box["unmet_kwh"].max() - box["unmet_kwh"].min()) * 0.08 or 0.5
        x0, x1 = box["cost_eur_day"].min() - dx, box["cost_eur_day"].max() + dx
        y0, y1 = box["unmet_kwh"].min() - dy, box["unmet_kwh"].max() + dy
        inside = merged["cost_eur_day"].between(x0, x1) & merged["unmet_kwh"].between(y0, y1)
    sc = _draw(ax, merged, mask, vmin, label_grid=not len(box),
               skip=None if inside is None else inside.to_numpy())
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    if len(box):
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, linestyle=":", edgecolor="grey"))
        _draw(axz, merged[inside].reset_index(drop=True), mask[inside.to_numpy()], vmin, label_grid=True,
              lims=((x0, x1), (y0, y1)))
        axz.set_title("Zoom (dotted box); grid points labelled wc{w_c}_wf{w_f}")
        fig.colorbar(sc, ax=[ax, axz], label="Jain index (final served ratios)")
    else:
        fig.colorbar(sc, ax=ax, label="Jain index (final served ratios)")
        fig.tight_layout()
    for a in fig.axes:
        if hasattr(a, "_pareto_labels"):
            _place_labels(a, a._pareto_labels)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path
