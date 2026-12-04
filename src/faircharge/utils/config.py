"""EnvConfig: station constants (configs/station.yaml) plus env switches (configs/env.yaml).

Owner: A (task A1). Contracts: Team Playbook v2.1, Section 3.
"""
from dataclasses import dataclass, fields, replace
from pathlib import Path

import yaml


@dataclass
class EnvConfig:
    # configs/station.yaml
    n_ports: int = 16
    rate_kw: float = 7.0
    p_max_kw: float = 50.0
    dt_h: float = 0.25
    steps_per_day: int = 96
    e_norm_kwh: float = 20.0
    t_norm_h: float = 12.0
    # configs/env.yaml
    w_c: float = 1.0
    w_u: float = 6.0
    w_f: float = 0.5
    gamma: float = 0.99
    sort_slots_by: str = "laxity"
    price_lookahead_h: int = 4
    urgency_shield: bool = False
    pref_cond: bool = False
    overload_penalty: float = 0.0
    # configs/data.yaml (B): thinning probability, calibrated in B1. 1.0 keeps every session.
    thin_q: float = 1.0

    def __post_init__(self):
        if not 0.0 < self.thin_q <= 1.0:
            raise ValueError(f"thin_q must be in (0, 1], got {self.thin_q}")
        if self.sort_slots_by not in ("laxity", "arrival"):
            raise ValueError(f"sort_slots_by must be 'laxity' or 'arrival', got {self.sort_slots_by!r}")


def load_config(station_path="configs/station.yaml", env_path="configs/env.yaml",
                data_path="configs/data.yaml", **overrides) -> EnvConfig:
    """Reads the YAML files into an EnvConfig; keyword overrides win (e.g. w_f=0.0 for AB1)."""
    known = {f.name for f in fields(EnvConfig)}
    values = {}
    for path in (station_path, env_path):
        values.update(yaml.safe_load(Path(path).read_text()) or {})
    if data_path and Path(data_path).exists():
        q = (yaml.safe_load(Path(data_path).read_text()) or {}).get("thin_q")
        if q is not None:
            values["thin_q"] = q
    unknown = set(values) - known
    if unknown:
        raise KeyError(f"unknown config keys: {sorted(unknown)}")
    return replace(EnvConfig(**values), **overrides)
