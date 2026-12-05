"""Owner: C. Two evaluate() calls give identical numbers; metric definitions; rules; statistics; plot style."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from faircharge.baselines import rules
from faircharge.baselines.rules import RULES, action_mode_of, equal_share, make_price_llf
from faircharge.env import obs as O
from faircharge.env.ev_env import EVChargeEnv
from faircharge.env.fixtures import busy_days, busy_prices
from faircharge.eval import plot_style
from faircharge.eval.evaluate import SUMMARY_KEYS, evaluate
from faircharge.eval.metrics import episode_metrics, gini, jain
from faircharge.eval.stats import bootstrap_ci, paired_wilcoxon
from faircharge.utils.config import EnvConfig

CFG = EnvConfig()


# ----------------------------------------------------------------------------- metrics
def test_jain_equal_is_one():
    assert jain([1, 1, 1, 1]) == pytest.approx(1.0)
    assert jain([0.3, 0.3, 0.3]) == pytest.approx(1.0)


def test_jain_one_takes_all_is_one_over_n():
    assert jain([1, 0, 0, 0]) == pytest.approx(0.25)
    assert jain([2, 0, 0, 0, 0]) == pytest.approx(0.2)


def test_gini_equal_is_zero_and_one_takes_all():
    assert gini([1, 1, 1, 1]) == pytest.approx(0.0)
    assert gini([1, 0, 0, 0]) == pytest.approx(0.75)  # (n-1)/n


def test_all_zero_convention():
    assert jain([0, 0, 0]) == 1.0
    assert gini([0, 0, 0]) == 0.0


def _day(power_kw=(7.0, 7.0), cost=(1.0, 2.0)):
    """Two steps; car 0 fully served and urgent, car 1 half served and not urgent, car 2 not served."""
    log = pd.DataFrame({
        "req_kwh": [10.0, 10.0, 5.0],
        "delivered_kwh": [10.0, 5.0, 0.0],
        "served_ratio": [1.0, 0.5, 0.0],
        "urgent": [True, False, True],
    })
    infos = [
        {"cost_eur": c, "energy_kwh": 1.75, "power_kw": np.array([p, 0.0] + [0.0] * 14), "blocked": b}
        for c, p, b in zip(cost, power_kw, (0, 1))
    ]
    return log, infos, [-1.0, -2.5]


def test_episode_metrics_values():
    log, infos, rewards = _day()
    m = episode_metrics(log, infos, rewards)
    assert m["cost_eur_day"] == pytest.approx(3.0)
    assert m["energy_kwh"] == pytest.approx(3.5)
    assert m["cost_per_kwh"] == pytest.approx(3.0 / 3.5)
    assert m["unmet_kwh"] == pytest.approx(10.0)          # 0 + 5 + 5
    assert m["delivered_pct"] == pytest.approx(60.0)      # 15 of 25 kWh
    assert m["served95_pct"] == pytest.approx(100.0 / 3)  # only car 0
    assert m["urgent_served_pct"] == pytest.approx(50.0)  # cars 0 and 2 are urgent; only car 0 served
    assert m["min_served"] == 0.0
    assert m["blocked"] == 1
    assert m["peak_kw"] == pytest.approx(7.0)
    assert m["return"] == pytest.approx(-3.5)
    assert m["jain"] == pytest.approx(jain([1.0, 0.5, 0.0]))


def test_blocked_cars_are_not_counted_as_unserved():
    log, infos, rewards = _day()
    with_blocked = pd.concat([log.assign(blocked=False),
                              pd.DataFrame({"req_kwh": [8.0], "delivered_kwh": [0.0], "served_ratio": [0.0],
                                            "urgent": [True], "blocked": [True]})], ignore_index=True)
    assert episode_metrics(with_blocked, infos, rewards) == episode_metrics(log, infos, rewards)


def test_blocked_is_counted_from_the_log_when_it_has_the_column():
    log, infos, rewards = _day()                      # per-step infos say 1 blocked arrival
    log["blocked"] = [False, False, False]
    log.loc[len(log)] = [8.0, 0.0, 0.0, True, True]   # two cars turned away at reset, invisible to the infos
    log.loc[len(log)] = [8.0, 0.0, 0.0, True, True]
    assert episode_metrics(log, infos, rewards)["blocked"] == 2
    assert episode_metrics(log.drop(columns="blocked"), infos, rewards)["blocked"] == 1


def test_fairness_functions_are_the_shared_ones():
    from faircharge.env import fairness

    assert jain is fairness.jain and gini is fairness.gini


def test_peak_power_above_station_limit_is_an_error():
    log, infos, rewards = _day(power_kw=(7.0, 50.5))
    with pytest.raises(ValueError, match="Station limit exceeded"):
        episode_metrics(log, infos, rewards)


def test_no_urgent_car_gives_nan_not_zero():
    log, infos, rewards = _day()
    log["urgent"] = False
    assert np.isnan(episode_metrics(log, infos, rewards)["urgent_served_pct"])


# ----------------------------------------------------------------------------- rules (on a hand-made table)
def fake_env(cars):
    """cars: list of dicts (laxity, arr, est_dep, kwh_left) in slot order; remaining slots are empty."""
    table = np.zeros((16, O.EV_TABLE_COLS))
    for s, c in enumerate(cars):
        table[s, O.OCC] = 1
        table[s, O.LAXITY_H] = c["laxity"]
        table[s, O.ARR_STEP] = c["arr"]
        table[s, O.EST_DEP_STEP] = c["est_dep"]
        table[s, O.KWH_LEFT] = c.get("kwh_left", 10.0)
    return SimpleNamespace(ev_table=lambda: table, cfg=CFG)


def obs_with_price_rank(rank):
    obs = np.zeros(O.OBS_DIM, dtype=np.float32)
    obs[O.PRICE_RANK_IN_DAY] = rank
    return obs


# slot 0 is the least-laxity car (A's slots are sorted by laxity), slot 2 arrived first, slot 1 leaves first
CARS = [dict(laxity=0.5, arr=30, est_dep=60), dict(laxity=2.0, arr=20, est_dep=40),
        dict(laxity=6.0, arr=10, est_dep=90)]


def order_of(action):
    """Slots from first served to last, among the cars of CARS."""
    return list(np.argsort(-action[1:4], kind="stable"))


def test_llf_edf_afap_orders_and_full_budget():
    env, obs = fake_env(CARS), obs_with_price_rank(0.1)
    assert order_of(rules.llf(obs, env)) == [0, 1, 2]    # by laxity
    assert order_of(rules.edf(obs, env)) == [1, 0, 2]    # by estimated departure
    assert order_of(rules.afap(obs, env)) == [2, 1, 0]   # by arrival
    for rule in (rules.llf, rules.edf, rules.afap):
        a = rule(obs, env)
        assert a[0] == 1.0 and a.shape == (17,)
        assert np.all(a[4:] == 0.0)                      # empty slots get nothing


def test_priority_rules_return_valid_actions():
    env, obs = fake_env(CARS), obs_with_price_rank(0.9)
    for name, rule in RULES.items():
        if action_mode_of(name) == "priority":
            a = rule(obs, env)
            assert a.shape == (17,) and np.all((a >= 0) & (a <= 1))


def test_price_llf_low_price_is_plain_llf():
    env, obs = fake_env(CARS), obs_with_price_rank(0.5)  # at the median is not above it
    np.testing.assert_array_equal(rules.price_llf(obs, env), rules.llf(obs, env))


def test_price_llf_high_price_limits_budget_to_urgent_cars():
    env, obs = fake_env(CARS), obs_with_price_rank(0.9)
    a = rules.price_llf(obs, env)                       # only the 0.5 h car is under 1 h
    assert a[0] == pytest.approx(CFG.rate_kw / CFG.p_max_kw)
    assert order_of(a) == [0, 1, 2]                     # same order as LLF
    wide = make_price_llf(laxity_limit_h=3.0)(obs, env)  # two cars under 3 h
    assert wide[0] == pytest.approx(2 * CFG.rate_kw / CFG.p_max_kw)


def test_price_llf_high_price_without_urgent_car_pauses():
    env = fake_env([dict(laxity=4.0, arr=1, est_dep=50)])
    assert rules.price_llf(obs_with_price_rank(0.9), env)[0] == 0.0


def test_price_llf_budget_counts_only_what_urgent_cars_can_take():
    env = fake_env([dict(laxity=0.2, arr=1, est_dep=50, kwh_left=0.5)])    # needs 2 kW this step
    assert rules.price_llf(obs_with_price_rank(0.9), env)[0] == pytest.approx(2.0 / CFG.p_max_kw)


def test_equal_share_water_filling():
    np.testing.assert_allclose(equal_share(np.full(16, 7.0), 50.0), np.full(16, 3.125))
    np.testing.assert_allclose(equal_share(np.array([1.0, 7.0, 7.0, 0.0, 7.0]), 12.0),
                               [1.0, 11 / 3, 11 / 3, 0.0, 11 / 3])
    np.testing.assert_allclose(equal_share(np.array([1.0, 2.0, 3.0]), 50.0), [1.0, 2.0, 3.0])
    assert equal_share(np.zeros(4), 50.0).sum() == 0.0


def test_round_robin_is_power_mode_and_respects_limits():
    assert action_mode_of("rr") == "power" and action_mode_of("llf") == "priority"
    env = fake_env([dict(laxity=1.0, arr=1, est_dep=50, kwh_left=100.0)] * 16)
    p = rules.rr(obs_with_price_rank(0.1), env)
    assert p.shape == (16,) and p.sum() <= CFG.p_max_kw + 1e-6 and np.all(p <= CFG.rate_kw)
    assert np.allclose(p, 50.0 / 16)


# ----------------------------------------------------------------------------- evaluate() on A's real env
@pytest.fixture(scope="module")
def data():
    sessions, prices = busy_days(n_days=3, cars_per_day=30), busy_prices(3)
    days = sorted(sessions["day"].unique())
    scenarios = [{"day": d, "thin_seed": s, "price_day": d} for d in days for s in range(2)]
    return sessions, prices, scenarios


def run_rule(data, name):
    sessions, prices, scenarios = data
    mode = action_mode_of(name)
    env = EVChargeEnv(CFG, sessions, prices, "train", action_mode=mode, scenarios=scenarios)
    return evaluate(RULES[name], scenarios, CFG, mode, name, env=env)


def test_evaluate_table_and_summary_shape(data):
    table, summary = run_rule(data, "llf")
    assert len(table) == len(data[2])
    assert list(summary) == list(SUMMARY_KEYS)
    assert summary["method"] == "llf" and summary["n_scenarios"] == len(data[2])
    assert summary["peak_kw"] <= CFG.p_max_kw + 1e-6


def same_summary(a, b):
    """Equal summaries; a NaN in both counts as equal (a plain == would call two NaNs different)."""
    assert list(a) == list(b)
    for key in a:
        assert a[key] == b[key] or (pd.isna(a[key]) and pd.isna(b[key])), key


@pytest.mark.parametrize("name", sorted(RULES))
def test_evaluate_is_deterministic(data, name):
    t1, s1 = run_rule(data, name)
    t2, s2 = run_rule(data, name)
    pd.testing.assert_frame_equal(t1, t2)
    same_summary(s1, s2)


def test_evaluate_sets_the_reward_weights_at_every_reset(data):
    from dataclasses import replace

    sessions, prices, scenarios = data
    cfg = replace(CFG, pref_cond=True)
    seen = []

    def spy(obs, env):
        seen.append(tuple(np.round(obs[O.PREF_WEIGHTS] * np.array(O.PREF_SCALE), 6)))
        return rules.llf(obs, env)

    def run_with(weights):
        seen.clear()
        env = EVChargeEnv(cfg, sessions, prices, "train", action_mode="priority", scenarios=scenarios[:2])
        evaluate(spy, scenarios[:2], cfg, "priority", "x", env=env, weights=weights)
        return set(seen)

    assert run_with(None) == {(cfg.w_c, cfg.w_u, cfg.w_f)}      # default: the main weights, never random ones
    assert run_with((2.0, 6.0, 0.0)) == {(2.0, 6.0, 0.0)}       # a Pareto grid point


def test_rules_respect_the_station_limit_and_llf_leaves_least_unmet(data):
    summaries = {name: run_rule(data, name)[1] for name in RULES}
    assert all(s["peak_kw"] <= CFG.p_max_kw + 1e-6 for s in summaries.values())
    assert summaries["llf"]["unmet_kwh"] == min(s["unmet_kwh"] for s in summaries.values())


def test_evaluate_rejects_wrong_action_mode_and_missing_env(data):
    sessions, prices, scenarios = data
    env = EVChargeEnv(CFG, sessions, prices, "train", action_mode="priority", scenarios=scenarios)
    with pytest.raises(ValueError):
        evaluate(rules.llf, scenarios, CFG, "meta", "x", env=env)
    with pytest.raises(ValueError):
        evaluate(rules.llf, scenarios, CFG, "power", "x", env=env)
    with pytest.raises(NotImplementedError):
        evaluate(rules.llf, scenarios, CFG, "priority", "x")


# ----------------------------------------------------------------------------- statistics and style
def test_bootstrap_ci_contains_mean_and_is_reproducible():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    mean, lo, hi = bootstrap_ci(values)
    assert mean == 3.0 and lo < mean < hi and (mean, lo, hi) == bootstrap_ci(values)
    assert bootstrap_ci([2.0]) == (2.0, 2.0, 2.0)
    assert all(np.isnan(bootstrap_ci([])))


def test_paired_wilcoxon():
    better = paired_wilcoxon(np.arange(1, 21) + 1.0, np.arange(1, 21) + 0.0)
    assert better["n"] == 20 and better["p_value"] < 0.001 and better["median_diff"] == 1.0
    same = paired_wilcoxon([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert same["p_value"] == 1.0
    assert paired_wilcoxon([1.0, np.nan, 3.0], [2.0, 5.0, 4.0])["n"] == 2
    with pytest.raises(ValueError):
        paired_wilcoxon([1.0], [1.0, 2.0])


def test_plot_style_one_colour_per_method():
    colours = [plot_style.style(m)["color"] for m in plot_style.LABELS if m != "oracle"]   # oracle = MPC's black, dashed
    assert len(set(colours)) == len(colours)
    assert plot_style.style("oracle")["linestyle"] == "--" and plot_style.style("mpc")["color"] == "#000000"
    with pytest.raises(KeyError):
        plot_style.style("nope")
    plot_style.check_panel(["d3qn", "qrdqn", "sac", "td3", "llf", "mpc", "oracle"])   # within the 8-colour limit


def test_plot_style_panel_limit():
    with pytest.raises(ValueError):
        plot_style.check_panel(["d3qn", "qrdqn", "ppo", "percar_ppo", "sac", "td3", "pref_sac", "masked_ppo", "bc"])


# ----------------------------------------------------------------------------- rules command line
import json  # noqa: E402


def test_scenarios_for_falls_back_when_the_scenario_file_does_not_match_the_data(monkeypatch):
    from faircharge.eval import methods
    from faircharge.utils import io

    sessions, prices = busy_days(n_days=2), busy_prices(2)
    day = sorted(sessions["day"])[0]
    good = [{"day": day, "thin_seed": 0, "price_day": day}]
    bad = [{"day": "2018-11-05", "thin_seed": 0, "price_day": "2018-11-05"}]    # real-data days, not in this data
    monkeypatch.setattr(io, "load_scenarios", lambda split, allow_test=False: good)
    assert methods.scenarios_for("train", sessions, prices) == (good, "data/scenarios_train.json")
    monkeypatch.setattr(io, "load_scenarios", lambda split, allow_test=False: bad)
    found, source = methods.scenarios_for("train", sessions, prices)
    assert found != bad and "does not match" in source
    EVChargeEnv(CFG, sessions, prices, "train", scenarios=found).reset()     # and they run
    monkeypatch.setattr(io, "load_scenarios", lambda split, allow_test=False: None)
    assert "not there yet" in methods.scenarios_for("train", sessions, prices)[1]


def test_rules_cli_writes_results_and_guards_the_test_split(tmp_path, monkeypatch):
    from faircharge.baselines.rules import main

    monkeypatch.chdir(tmp_path)    # the command must not depend on where it is started
    main(["--split", "val", "--data", "fixture", "--out", str(tmp_path)])
    for name in RULES:
        summary = json.loads((tmp_path / "val" / f"{name}.json").read_text())
        assert set(SUMMARY_KEYS) <= set(summary) and summary["algo"] == name and summary["split"] == "val"
        assert (tmp_path / "val" / f"{name}_per_scenario.parquet").exists()
    main(["--tune", "--data", "fixture", "--out", str(tmp_path)])
    assert len(pd.read_csv(tmp_path / "tables" / "price_llf_tuning.csv")) == 4
    with pytest.raises(SystemExit):
        main(["--split", "test", "--data", "fixture", "--out", str(tmp_path)])
