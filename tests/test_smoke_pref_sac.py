"""Owner: C. Pref_sac: train 2k steps through the harness, reload, evaluate on 2 scenarios at two weight settings."""
import json

import numpy as np
import pytest
import yaml

pytest.importorskip("stable_baselines3")

from faircharge.env import obs as O  # noqa: E402
from faircharge.rl import train  # noqa: E402
from faircharge.rl.pref import check_weight_grid, resolve_config  # noqa: E402
from faircharge.rl.registry import load_policy  # noqa: E402
from faircharge.utils.config import EnvConfig  # noqa: E402

# Small network and buffer so the smoke run is fast. The real pref_sac.yaml uses base_config: sac_tuned (made by tuning);
# the smoke test uses the untuned configs/algos/sac.yaml so it runs on a fresh clone.
SMALL = {"algo": "pref_sac", "action_mode": "priority", "base_config": "sac", "pref_cond": True, "seeds": 3,
         "steps": 600000, "weight_grid": {"w_f": [0.0, 0.5, 2.0], "w_c": [0.5, 1.0, 2.0], "w_u": 6.0},
         "net_arch": [32, 32], "buffer_size": 5000, "batch_size": 32, "learning_starts": 200}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pref_sac")
    cfg_path = tmp / "pref_small.yaml"
    cfg_path.write_text(yaml.safe_dump(SMALL))
    return train.main(["--algo", "pref_sac", "--tag", "smoke", "--seed", "0", "--config", str(cfg_path),
                       "--steps", "2000", "--data", "fixture", "--eval-every", "1000", "--out", str(tmp / "run")])


def test_resolved_config_is_the_base_sac_config_plus_overrides():
    base = yaml.safe_load(open(train._repo_path("configs/algos/sac.yaml")))
    r = resolve_config(SMALL)
    assert r["algo"] == "pref_sac" and r["pref_cond"] is True
    assert r["net_arch"] == [32, 32] and r["buffer_size"] == 5000                 # overridden
    assert r["tau"] == base["tau"] and r["learning_rate"] == base["learning_rate"]  # inherited
    assert not {"base_config", "seeds", "steps", "weight_grid"} & set(r)
    with pytest.raises(FileNotFoundError):                                         # SAC not tuned yet
        resolve_config({**SMALL, "base_config": "no_such_config"})


def test_weight_grid_must_match_the_env():
    check_weight_grid(SMALL, EnvConfig(pref_cond=True))
    with pytest.raises(ValueError):
        check_weight_grid({**SMALL, "weight_grid": {"w_f": [0.0, 1.0], "w_c": [1.0], "w_u": 6.0}}, EnvConfig())


def test_run_folder_has_the_contract_files_and_the_resolved_config(run):
    for name in ("config.yaml", "curves.csv", "best_model.zip", "val_summary.json", "val_per_scenario.parquet",
                 "stdout.log"):
        assert (run / name).exists(), name
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    assert cfg["algo"] == "pref_sac" and cfg["status"] == "done"
    assert cfg["env_cfg"]["pref_cond"] is True and cfg["algo_cfg_resolved"]["net_arch"] == [32, 32]
    assert np.isfinite(json.loads((run / "val_summary.json").read_text())["val_return"])


def test_reload_reads_the_weights_and_gives_valid_actions(run):
    from faircharge.env.ev_env import EVChargeEnv
    from faircharge.env.fixtures import fixture_dataset
    from faircharge.eval.evaluate import evaluate
    from faircharge.eval.methods import env_config_of_run
    from faircharge.rl.common import default_scenarios

    sessions, prices = fixture_dataset()
    cfg = env_config_of_run(run)
    assert cfg.pref_cond
    env = EVChargeEnv(cfg, sessions, prices, "val", action_mode="priority")
    scenarios = default_scenarios(sessions, prices, "val")[:2]
    policy = load_policy(run)
    actions = {}
    for w in ((0.5, 6.0, 0.0), (2.0, 6.0, 2.0)):
        obs, _ = env.reset(options={"scenario": scenarios[0], "weights": w})
        assert obs.shape == (124,)
        np.testing.assert_allclose(obs[O.PREF_WEIGHTS], np.asarray(w) / np.asarray(O.PREF_SCALE))
        actions[w] = policy(obs, env)
        assert actions[w].shape == (17,) and np.all((actions[w] >= 0) & (actions[w] <= 1))
        table, summary = evaluate(policy, scenarios, cfg, "priority", "pref_sac", env=env, weights=w)
        assert len(table) == 2 and np.isfinite(summary["return"])
    np.testing.assert_allclose(policy(obs, env), actions[(2.0, 6.0, 2.0)])           # deterministic
