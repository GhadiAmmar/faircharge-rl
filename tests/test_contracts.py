"""Owner: A. Guards the fixed contracts of Playbook 3.3 and 3.5: configs and code must agree."""
from pathlib import Path

import yaml

from faircharge.env import obs
from faircharge.utils.config import EnvConfig

ROOT = Path(__file__).resolve().parents[1]


def test_observation_layout():
    assert obs.N_SLOTS * obs.SLOT_DIM == 112
    assert len(obs.SLOT_FEATURES) == obs.SLOT_DIM
    assert obs.PRICE_NOW == 112 and obs.LAST_POWER == 120
    assert obs.OBS_DIM == 121
    assert (obs.PREF_WEIGHTS.start, obs.PREF_WEIGHTS.stop) == (121, 124)


def test_configs_match_env_config():
    cfg = EnvConfig()
    for name in ("station.yaml", "env.yaml"):
        values = yaml.safe_load((ROOT / "configs" / name).read_text())
        for key, value in values.items():
            assert getattr(cfg, key) == value, f"{name}: {key}"


def test_station_limit_is_scarce():
    cfg = EnvConfig()
    assert cfg.p_max_kw < cfg.n_ports * cfg.rate_kw


def test_every_algorithm_has_a_config():
    algos = {"d3qn", "qrdqn", "ppo", "percar_ppo", "sac", "td3", "pref_sac", "masked_ppo", "bc"}
    found = {p.stem for p in (ROOT / "configs" / "algos").glob("*.yaml")}
    assert algos <= found
