"""Pair scored exports and compute gaps against the LP reference."""

import hashlib
import json

import pandas as pd

from compare import SCENARIO_KEY


METRICS = ["cost_eur_day", "unmet_kwh", "jain"]
GAP_COLUMNS = ["cost_gap_eur_day", "unmet_gap_kwh_day", "jain_shortfall"]
GAP_DEFINITION = {
    "cost": "method minus oracle",
    "unmet": "method minus oracle",
    "jain": "oracle minus method",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def scenario_keys(table):
    keys = table[SCENARIO_KEY]
    if keys.isna().any().any():
        raise ValueError("Null scenario pairing key")
    return pd.MultiIndex.from_frame(keys.astype(str))


def scenario_key_digest(keys):
    """Hash the sorted string triples as compact UTF-8 JSON, independent of row order."""
    return digest(json.dumps(sorted(keys), separators=(",", ":")).encode("utf-8"))


def align(table, expected, source):
    keys = scenario_keys(table)
    if len(keys) != len(expected) or not keys.is_unique or set(keys) != set(expected):
        raise ValueError(f"Scenario keys differ from the expected cases or contain duplicates: {source}")
    return table.set_axis(keys).reindex(expected)


def paired_gaps(data, reference, method, seed):
    delta = pd.DataFrame({
        "cost_gap_eur_day": data.cost_eur_day - reference.cost_eur_day,
        "unmet_gap_kwh_day": data.unmet_kwh - reference.unmet_kwh,
        "jain_shortfall": reference.jain - data.jain,
    }).reset_index()
    delta.insert(0, "seed", seed)
    delta.insert(0, "method", method)
    return delta


def seed_mean_gaps(paired):
    return paired.groupby(["method", "seed"], dropna=False)[GAP_COLUMNS].mean().reset_index()
