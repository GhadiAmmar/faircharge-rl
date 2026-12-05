"""Download Caltech ACN-Data sessions (1 Nov 2018 to 31 Dec 2019) into data/raw (cached).

Owner: B (task B1). Contracts: Team Playbook v2.1, Section 3.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from faircharge.utils import io

API_ROOT = "https://ev.caltech.edu/api/v1/"
TZ = "America/Los_Angeles"
GMT_FORMAT = "%a, %d %b %Y %H:%M:%S GMT"


def read_token(env_file=None) -> str:
    """ACN_API_TOKEN from the environment, else from .env. The API takes it as the username, password blank."""
    token = os.environ.get("ACN_API_TOKEN", "").strip()
    path = Path(env_file or io.REPO_ROOT / ".env")
    if not token and path.exists():
        for line in path.read_text().splitlines():
            if line.strip().startswith("ACN_API_TOKEN="):
                token = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not token:
        raise RuntimeError("ACN_API_TOKEN is not set: put it in .env (see .env.example)")
    return token


def month_windows(start: str, end: str) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """(label, from, to) per calendar month in local time, as UTC bounds; `to` is exclusive."""
    first = pd.Timestamp(start).to_period("M")
    last = pd.Timestamp(end).to_period("M")
    out = []
    for month in pd.period_range(first, last, freq="M"):
        lo = pd.Timestamp(month.start_time, tz=TZ).tz_convert("UTC")
        hi = pd.Timestamp((month + 1).start_time, tz=TZ).tz_convert("UTC")
        out.append((str(month), lo, hi))
    return out


def fetch_window(site: str, lo: pd.Timestamp, hi: pd.Timestamp, token: str, timeout: float = 120) -> list[dict]:
    """Every session whose connectionTime is in [lo, hi), following the API's pagination."""
    import requests

    where = (f'connectionTime>="{lo.strftime(GMT_FORMAT)}" and '
             f'connectionTime<"{hi.strftime(GMT_FORMAT)}"')
    url, params, items = f"{API_ROOT}sessions/{site}", {"where": where, "max_results": 1000}, []
    with requests.Session() as http:
        while url:
            r = http.get(url, params=params, auth=(token, ""), timeout=timeout)
            r.raise_for_status()
            body = r.json()
            items.extend(body.get("_items", []))
            nxt = body.get("_links", {}).get("next", {}).get("href")
            url, params = (API_ROOT + nxt.lstrip("/") if nxt else None), None
    return items


def download(site="caltech", start="2018-11-01", end="2019-12-31", raw_dir=None, token=None,
             force=False) -> list[Path]:
    """One file per month, data/raw/acn_{site}_{YYYY-MM}.json; months already on disk are skipped."""
    raw_dir = Path(raw_dir or io.REPO_ROOT / "data" / "raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    token = token or read_token()
    paths = []
    for label, lo, hi in month_windows(start, end):
        path = raw_dir / f"acn_{site}_{label}.json"
        if path.exists() and not force:
            print(f"{path.name}: cached")
        else:
            items = fetch_window(site, lo, hi, token)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(items))
            tmp.replace(path)
            print(f"{path.name}: {len(items)} sessions")
        paths.append(path)
    return paths


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Download ACN-Data sessions into data/raw (cached per month)")
    parser.add_argument("--force", action="store_true", help="download months that are already cached")
    args = parser.parse_args()
    cfg = io.load_yaml(io.REPO_ROOT / "configs" / "data.yaml")
    download(cfg["site"], str(cfg["start"]), str(cfg["end"]), force=args.force)


if __name__ == "__main__":
    main()
