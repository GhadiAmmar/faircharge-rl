"""EnvConfig: station constants (configs/station.yaml) plus env switches (configs/env.yaml).

Owner: A (task A1). Contracts: Team Playbook v2.1, Section 3.
"""

from dataclasses import dataclass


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


# TODO(A1): load_config(station_path, env_path) -> EnvConfig
