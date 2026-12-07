"""Figure F7: arrival hour, stay length and requested energy, train versus test.

Reads data/sessions.parquet and data/prices.parquet only. Does not load scenario
files and does not run the environment.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from faircharge.data.prices import price_ratio  # noqa: E402
from faircharge.utils import io  # noqa: E402

TRAIN_COLOR = "#007A5A"
TEST_COLOR = "#0072B2"


def _session_rows(sessions: pd.DataFrame, dt_h: float) -> pd.DataFrame:
    rows = []
    for split, part in sessions.groupby("split"):
        stay_h = (part["dep_step"] - part["arr_step"]) * dt_h
        arr_h = part["arr_step"] * dt_h
        hour = (part["arr_step"] // 4).astype(int)
        peak = int(hour.mode().iloc[0])
        rows.append({
            "split": split,
            "n_sessions": int(len(part)),
            "n_days": int(part["day"].nunique()),
            "arr_hour_mean": float(arr_h.mean()),
            "arr_hour_median": float(arr_h.median()),
            "stay_h_mean": float(stay_h.mean()),
            "stay_h_median": float(stay_h.median()),
            "req_kwh_mean": float(part["req_kwh"].mean()),
            "req_kwh_median": float(part["req_kwh"].median()),
            "peak_arrival_hour": peak,
            "user_request_share": float((part["req_source"] == "user").mean()),
            "estimate_differs_share": float((part["est_dep_step"] != part["dep_step"]).mean()),
        })
    return pd.DataFrame(rows)


def _price_rows(prices: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in ("train", "val", "test"):
        stats = price_ratio(prices, split)
        rows.append({
            "split": split,
            "n_price_days": stats["days"],
            "daily_max_over_mean_mean": stats["mean"],
            "daily_max_over_mean_median": stats["median"],
            "daily_max_over_mean_max": stats["max"],
        })
    return pd.DataFrame(rows)


def _hist(ax, train, test, bins, xlabel: str) -> None:
    ax.hist(train, bins=bins, density=True, histtype="stepfilled", alpha=0.45,
            color=TRAIN_COLOR, label="train")
    ax.hist(test, bins=bins, density=True, histtype="step", linewidth=1.6,
            color=TEST_COLOR, label="test")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    ax.legend(frameon=False)


def main() -> None:
    station = io.load_yaml(ROOT / "configs" / "station.yaml")
    dt_h = float(station["dt_h"])
    sessions = pd.read_parquet(ROOT / "data" / "sessions.parquet")
    prices = pd.read_parquet(ROOT / "data" / "prices.parquet")
    summary = _session_rows(sessions, dt_h)
    ratios = _price_rows(prices)

    fig_dir = ROOT / "results" / "figures"
    tab_dir = ROOT / "results" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tab_dir / "f7_data_summary.csv", index=False)
    ratios.to_csv(tab_dir / "f7_price_ratio.csv", index=False)

    train = sessions[sessions["split"] == "train"]
    test = sessions[sessions["split"] == "test"]
    train_stay = (train["dep_step"] - train["arr_step"]) * dt_h
    test_stay = (test["dep_step"] - test["arr_step"]) * dt_h
    stay_max = float(max(train_stay.max(), test_stay.max()))
    req_max = float(max(train["req_kwh"].max(), test["req_kwh"].max()))
    # Bins cover every observation; stay edges are half-hour steps, energy edges are 2 kWh.
    stay_hi = int((stay_max // 0.5) + 2)
    req_hi = int((req_max // 2) + 2) * 2
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.8))
    _hist(axes[0], train["arr_step"] * dt_h, test["arr_step"] * dt_h,
          bins=range(0, 25), xlabel="arrival hour")
    _hist(axes[1], train_stay, test_stay,
          bins=[i * 0.5 for i in range(0, stay_hi + 1)], xlabel="stay (h)")
    _hist(axes[2], train["req_kwh"], test["req_kwh"],
          bins=range(0, req_hi + 2, 2), xlabel="requested energy (kWh)")
    fig.tight_layout()
    fig.savefig(fig_dir / "F7_data.png", dpi=160, bbox_inches="tight")
    fig.savefig(fig_dir / "F7_data.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {fig_dir / 'F7_data.png'}")
    print(f"stay_max={stay_max} stay_bins_to={stay_hi * 0.5} req_max={req_max} req_bins_to={req_hi}")
    print(summary.to_string(index=False))
    print(ratios.to_string(index=False))


if __name__ == "__main__":
    main()
