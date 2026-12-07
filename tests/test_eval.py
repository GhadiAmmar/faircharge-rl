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


def test_evaluate_car_logs_do_not_change_the_numbers(data):
    """C6 stores per-car logs: one log per day, tagged with its scenario, and the same table and summary."""
    sessions, prices, scenarios = data
    env = EVChargeEnv(CFG, sessions, prices, "train", action_mode="priority", scenarios=scenarios)
    logs = []
    t1, s1 = evaluate(rules.llf, scenarios, CFG, "priority", "llf", env=env, car_logs=logs)
    t2, s2 = run_rule(data, "llf")
    pd.testing.assert_frame_equal(t1, t2)
    same_summary(s1, s2)
    assert len(logs) == len(scenarios)
    for log, scenario in zip(logs, scenarios):
        assert {"req_kwh", "delivered_kwh", "blocked"} <= set(log.columns)
        assert (log["day"] == scenario["day"]).all() and (log["thin_seed"] == scenario["thin_seed"]).all()


def test_run_test_refuses_a_second_run_without_a_reason(tmp_path):
    import importlib.util
    import json

    from faircharge.utils import io

    spec = importlib.util.spec_from_file_location("run_test", io.REPO_ROOT / "scripts" / "run_test.py")
    run_test = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_test)
    record = {"code_commit": "abc", "started_utc": "t0", "status": "running"}
    run_test.take_lock(tmp_path, dict(record), None)
    with pytest.raises(SystemExit, match="REFUSED"):
        run_test.take_lock(tmp_path, {**record, "started_utc": "t1"}, None)
    run_test.take_lock(tmp_path, {**record, "started_utc": "t2"}, "bug fixed in def456")
    assert (tmp_path / "test_run_previous_1.json").exists()
    assert "bug fixed in def456" in (tmp_path / "reruns.md").read_text()
    assert json.loads((tmp_path / "test_run.json").read_text())["rerun"]["n"] == 1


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


# ----------------------------------------------------------------------------- stress transforms
from faircharge.eval.stress import STRESS_NAMES, apply_stress  # noqa: E402


@pytest.fixture(scope="module")
def raw():
    return busy_days(n_days=3, cars_per_day=30), busy_prices(3)


def test_stress_names_are_the_five_of_the_playbook():
    assert STRESS_NAMES == ("arrivals_x1.5", "limit_35kw", "price_spikes", "perfect_departures", "noisy_departures")


def test_stress_never_modifies_its_inputs(raw):
    sessions, prices = raw
    s0, p0 = sessions.copy(), prices.copy()
    for name in STRESS_NAMES:
        apply_stress(name, sessions, prices, CFG)
    pd.testing.assert_frame_equal(sessions, s0)
    pd.testing.assert_frame_equal(prices, p0)


def test_more_arrivals(raw):
    sessions, prices = raw
    new, p, cfg = apply_stress("arrivals_x1.5", sessions, prices, CFG)
    assert len(new) == 135 and new["session_id"].is_unique       # 90 -> +50% = 135
    assert (new.groupby("day").size() == 45).all()
    pd.testing.assert_frame_equal(p, prices)
    assert cfg == CFG


def test_station_limit(raw):
    sessions, prices = raw
    new_s, new_p, cfg = apply_stress("limit_35kw", sessions, prices, CFG)
    assert cfg.p_max_kw == 35.0 and cfg.rate_kw == CFG.rate_kw
    pd.testing.assert_frame_equal(new_s, sessions)


def test_price_spikes_raise_some_prices_and_are_seeded(raw):
    sessions, prices = raw
    _, spiked, _ = apply_stress("price_spikes", sessions, prices, CFG, seed=1)
    ratio = spiked["eur_per_kwh"].to_numpy() / prices["eur_per_kwh"].to_numpy()
    assert ratio.min() == pytest.approx(1.0) and ratio.max() == pytest.approx(3.0, rel=1e-5)
    assert 0 < (ratio > 1.5).sum() <= 3 * 2 * 4                  # at most 2 windows of 4 steps per day
    _, again, _ = apply_stress("price_spikes", sessions, prices, CFG, seed=1)
    pd.testing.assert_frame_equal(spiked, again)
    _, other, _ = apply_stress("price_spikes", sessions, prices, CFG, seed=2)
    assert not spiked["eur_per_kwh"].equals(other["eur_per_kwh"])


def test_price_spikes_touch_only_the_evaluated_split(raw):
    """The env scales prices by the mean of the TRAIN days: spiking those would shift what the agent sees."""
    sessions, prices = raw
    both = pd.concat([prices.assign(split="train"),
                      prices.assign(split="val", price_day=pd.to_datetime(prices["price_day"]) + pd.Timedelta(days=30))], ignore_index=True)
    _, spiked, _ = apply_stress("price_spikes", sessions, both, CFG, seed=1, split="val")
    train = both["split"] == "train"
    pd.testing.assert_frame_equal(spiked[train], both[train])                  # training days: untouched
    assert (spiked.loc[~train, "eur_per_kwh"] > both.loc[~train, "eur_per_kwh"]).any()
    assert spiked["eur_per_kwh"].dtype == both["eur_per_kwh"].dtype
    assert spiked.loc[train, "eur_per_kwh"].mean() == pytest.approx(float(prices["eur_per_kwh"].mean()))


def test_departure_estimates(raw):
    sessions, prices = raw
    perfect, _, _ = apply_stress("perfect_departures", sessions, prices, CFG)
    assert (perfect["est_dep_step"] == perfect["dep_step"]).all()
    noisy, _, _ = apply_stress("noisy_departures", sessions, prices, CFG)
    diff = (noisy["est_dep_step"] - noisy["dep_step"]).to_numpy()
    assert np.abs(diff).max() <= 4 and (diff != 0).any()
    assert (noisy["est_dep_step"] > noisy["arr_step"]).all() and (noisy["est_dep_step"] <= 96).all()


def test_stressed_data_runs_through_evaluate(raw):
    sessions, prices = raw
    scenarios = [{"day": d, "thin_seed": 0, "price_day": d} for d in sorted(sessions["day"].unique())]
    for name in STRESS_NAMES:
        s, p, cfg = apply_stress(name, sessions, prices, CFG)
        env = EVChargeEnv(cfg, s, p, "train", action_mode="priority", scenarios=scenarios)
        _, summary = evaluate(rules.llf, scenarios, cfg, "priority", name, env=env)
        assert summary["peak_kw"] <= cfg.p_max_kw + 1e-6


# ----------------------------------------------------------------------------- Pareto, rules CLI, stress and compare scripts
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

from faircharge.eval.methods import write_result  # noqa: E402
from faircharge.eval.pareto import non_dominated, plot_pareto  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_non_dominated():
    cost, unmet = [1.0, 2.0, 3.0, 2.0, 1.0], [5.0, 3.0, 1.0, 4.0, 5.0]
    # point 3 (2, 4) is beaten by point 1 (2, 3); point 4 (1, 5) equals point 0, so neither dominates the other
    assert non_dominated(cost, unmet).tolist() == [True, True, True, False, True]


def test_plot_pareto_writes_a_png(tmp_path):
    pts = pd.DataFrame({"method": ["llf", "sac", "sac"], "cost_eur_day": [20.0, 18.0, 19.0], "unmet_kwh": [1.0, 3.0, 2.0],
                        "jain": [0.99, 0.9, 0.95], "note": ["", "wc1_wf0", "wc2_wf2"]})
    assert plot_pareto(pts, tmp_path / "p.png").stat().st_size > 1000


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
    from faircharge.eval.methods import eval_config

    grid = eval_config()["price_llf"]["tune_grid_h"]
    assert len(pd.read_csv(tmp_path / "tables" / "price_llf_tuning.csv")) == len(grid)
    with pytest.raises(SystemExit):
        main(["--split", "test", "--data", "fixture", "--out", str(tmp_path)])


def test_stress_script_runs_rules_and_guards_the_test_split(tmp_path, monkeypatch):
    script = load_script("stress_test")
    monkeypatch.chdir(tmp_path)    # config files are found from anywhere
    script.main(["--split", "val", "--rules", "--data", "fixture", "--results", str(tmp_path),
                 "--stress", "limit_35kw", "perfect_departures"])
    for stress in ("limit_35kw", "perfect_departures"):
        assert len(list((tmp_path / "val" / "stress" / stress).glob("*.json"))) == len(RULES)
    assert json.loads((tmp_path / "val" / "stress" / "limit_35kw" / "llf.json").read_text())["stress"] == "limit_35kw"
    with pytest.raises(SystemExit):
        script.main(["--split", "test", "--rules", "--data", "fixture", "--results", str(tmp_path)])
    with pytest.raises(SystemExit):
        script.main(["--split", "val", "--data", "fixture", "--results", str(tmp_path)])   # nothing selected


def fake_result(results, algo, tag, seed, cost, unmet, jain_, ret, scen_shift, split="val"):
    """A summary and per-scenario table in the files' format (numbers are made up for the test)."""
    table = pd.DataFrame({"day": ["d1", "d1", "d2", "d2"], "thin_seed": [0, 1, 0, 1], "price_day": "p",
                          "return": np.array([ret, ret + 1, ret - 1, ret + 2]) + scen_shift,
                          "unmet_kwh": [unmet] * 4, "cost_eur_day": [cost] * 4, "jain": [jain_] * 4})
    summary = {k: None for k in SUMMARY_KEYS} | {"method": algo.upper(), "algo": algo, "tag": tag, "seed": seed,
                                                 "split": split, "cost_eur_day": cost, "unmet_kwh": unmet,
                                                 "jain": jain_, "return": ret}
    if algo in ("llf", "mpc"):
        write_result(results / split, algo, table, summary)
    else:
        run = results / "runs" / algo / tag / f"seed{seed}"
        run.mkdir(parents=True, exist_ok=True)
        table.to_parquet(run / f"{split}_per_scenario.parquet")
        summary["evaluator"] = "eval.evaluate"
        (run / f"{split}_summary.json").write_text(json.dumps(summary))


def test_compare_builds_tables_pareto_and_paired_tests(tmp_path):
    compare = load_script("compare")
    fake_result(tmp_path, "llf", "rules", None, 20.0, 1.0, 0.99, -10.0, 0.0)
    fake_result(tmp_path, "mpc", "mpc", None, 19.0, 0.5, 0.99, -9.0, 0.0)
    for seed, shift in enumerate((0.0, 0.2, 0.4)):
        fake_result(tmp_path, "sac", "main", seed, 21.0 + seed, 2.0, 0.95, -8.0, shift)
        fake_result(tmp_path, "td3", "main", seed, 22.0, 3.0, 0.9, -12.0, shift)
        fake_result(tmp_path, "sac", "ab1", seed, 99.0, 99.0, 0.1, -99.0, shift)    # other tag: not in the main table
    out = compare.run(tmp_path, "val")
    table = out["main"].set_index("key")
    assert set(table.index) == {"llf", "mpc", "sac", "td3"}
    assert table.loc["sac", "n_seeds"] == 3 and table.loc["sac", "cost_eur_day"] == pytest.approx(22.0)
    assert table.loc["sac", "cost_eur_day_lo"] < 22.0 < table.loc["sac", "cost_eur_day_hi"]
    assert table.loc["llf", "n_seeds"] == 1
    assert (tmp_path / "tables" / "main_val.md").read_text().startswith("| method |")
    assert compare.family_bests(compare.main_rows(compare.collect(tmp_path, "val"))) == {"C": "sac"}
    paired = out["paired"]
    assert set(zip(paired["a"], paired["b"])) == {("sac", "llf"), ("sac", "mpc")}
    assert set(paired["metric"]) == set(compare.PAIRED_METRICS) and (paired["n"] == 4).all()
    assert (tmp_path / "figures" / "pareto_val.png").exists()


def test_compare_test_split_picks_family_representatives_on_val(tmp_path):
    """On test, each family's representative is the one best on validation, even if another wins on test."""
    compare = load_script("compare")
    for split in ("val", "test"):
        fake_result(tmp_path, "llf", "rules", None, 20.0, 1.0, 0.99, -10.0, 0.0, split)
        fake_result(tmp_path, "mpc", "mpc", None, 19.0, 0.5, 0.99, -9.0, 0.0, split)
    for seed, shift in enumerate((0.0, 0.2, 0.4)):
        fake_result(tmp_path, "sac", "main", seed, 21.0, 2.0, 0.95, -8.0, shift, "val")     # SAC best on val
        fake_result(tmp_path, "td3", "main", seed, 22.0, 3.0, 0.90, -12.0, shift, "val")
        fake_result(tmp_path, "sac", "main", seed, 21.0, 2.0, 0.95, -12.0, shift, "test")
        fake_result(tmp_path, "td3", "main", seed, 22.0, 3.0, 0.90, -8.0, shift, "test")    # TD3 best on test
    out = compare.run(tmp_path, "test")
    assert set(out["paired"]["a"]) == {"sac"}
    md = (tmp_path / "tables" / "main_test.md").read_text()
    assert "0.950" in md and "0.95 " not in md      # Jain with 3 decimals


def test_compare_skips_fixture_runs_and_quick_rollout_summaries(tmp_path):
    compare = load_script("compare")
    fake_result(tmp_path, "llf", "rules", None, 20.0, 1.0, 0.99, -10.0, 0.0)
    fake_result(tmp_path, "sac", "main", 0, 21.0, 2.0, 0.95, -8.0, 0.0)
    fake_result(tmp_path, "td3", "main", 0, 22.0, 3.0, 0.9, -12.0, 0.0)      # trained on the fixture
    fake_result(tmp_path, "ppo", "main", 0, 23.0, 4.0, 0.9, -13.0, 0.0)      # scored by the quick rollout
    td3 = tmp_path / "runs" / "td3" / "main" / "seed0"
    (td3 / "config.yaml").write_text("data_source: fixture\n")
    (tmp_path / "runs" / "sac" / "main" / "seed0" / "config.yaml").write_text("data_source: synth\n")
    ppo = tmp_path / "runs" / "ppo" / "main" / "seed0" / "val_summary.json"
    ppo.write_text(json.dumps({**json.loads(ppo.read_text()), "evaluator": "harness quick rollout"}))

    out = compare.run(tmp_path, "val")
    assert set(out["main"]["key"]) == {"llf", "sac"}
    reasons = dict((Path(f).parent.parent.parent.name, r) for f, r in out["skipped"])
    assert set(reasons) == {"td3", "ppo"}
    assert "fixture" in reasons["td3"] and "quick rollout" in reasons["ppo"]
    kept = compare.run(tmp_path, "val", allow_fixture=True)                       # smoke checks only
    assert set(kept["main"]["key"]) == {"llf", "sac", "td3"}


def test_compare_skips_fixture_result_files(tmp_path):
    compare = load_script("compare")
    fake_result(tmp_path, "llf", "rules", None, 20.0, 1.0, 0.99, -10.0, 0.0)
    path = tmp_path / "val" / "llf.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "data_source": "fixture"}))
    assert compare.collect(tmp_path, "val").empty
    assert len(compare.collect(tmp_path, "val", allow_fixture=True)) == 1


def test_a_run_is_evaluated_in_the_environment_it_was_trained_with(tmp_path):
    """Preference-conditioned runs have 3 extra inputs; the default environment would crash them."""
    from dataclasses import asdict

    from faircharge.eval.methods import env_config_of_run, repo_config

    assert env_config_of_run(tmp_path) == repo_config()                           # no config.yaml: defaults
    pref = EnvConfig(pref_cond=True, w_f=1.0)
    (tmp_path / "config.yaml").write_text(json.dumps({"env_cfg": {**asdict(pref), "removed_key": 1}}))
    cfg = env_config_of_run(tmp_path)
    assert cfg == pref
    sessions, prices = busy_days(n_days=3, cars_per_day=30), busy_prices(3)
    s2, p2, cfg2 = apply_stress("limit_35kw", sessions, prices, cfg)
    n_pref = EVChargeEnv(cfg2, s2, p2, "train", action_mode="priority").observation_space.shape[0]
    n_default = EVChargeEnv(EnvConfig(), sessions, prices, "train", action_mode="priority").observation_space.shape[0]
    assert (n_pref, cfg2.pref_cond, cfg2.p_max_kw) == (n_default + 3, True, 35.0)


# ----------------------------------------------------------------------------- C5: Pareto zoom and grid helpers
def test_plot_pareto_zoom_merges_coincident_points(tmp_path):
    from faircharge.eval.pareto import _merge_coincident

    pts = pd.DataFrame({"method": ["oracle"] * 3 + ["pref_sac"] * 2 + ["mpc"],
                        "cost_eur_day": [9.0, 9.0, 9.0, 10.0, 10.5, 8.0], "unmet_kwh": [0.0, 0.0, 0.0, 5.0, 1.0, 20.0],
                        "jain": [1.0, 1.0, 1.0, 0.98, 0.99, 0.9], "note": ["", "wc1_wf0", "wc2_wf2", "wc2_wf0", "wc1_wf0", ""]})
    pts["_nd"] = non_dominated(pts["cost_eur_day"], pts["unmet_kwh"])
    merged = _merge_coincident(pts)
    oracle = merged[merged["method"] == "oracle"]
    assert len(oracle) == 1 and oracle["note"].iloc[0] == "(all weights)" and bool(oracle["_nd"].iloc[0])
    path = plot_pareto(pts.drop(columns="_nd"), tmp_path / "z.png", zoom=["oracle", "pref_sac"])
    assert path.stat().st_size > 1000


def test_pareto_grid_names_match_d_files(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("pareto_grid", Path(__file__).parents[1] / "scripts" / "pareto_grid.py")
    pg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pg)
    assert pg.point_name(0.5, 0.0) == "wc0.5_wf0" and pg.point_name(1.0, 2.0) == "wc1_wf2"
    (tmp_path / "oracle.json").write_text("{}")
    assert pg.oracle_file(tmp_path, 1.0, 0.5).name == "oracle.json"          # main weights: D's oracle.json
    assert pg.oracle_file(tmp_path, 2.0, 0.0).name == "oracle_grid_wc2_wf0.json"


def test_run_is_usable_accepts_done_and_time_guard_stops():
    from faircharge.eval.methods import run_is_usable

    assert run_is_usable("done")
    assert run_is_usable("stopped by the Kaggle time guard (11.3 h) after the 520k-step eval, planned 600k; ...")
    assert run_is_usable("stopped_by_time_guard")             # the spelling in val_summary.json
    assert not run_is_usable("failed: RuntimeError: boom") and not run_is_usable(None) and not run_is_usable("missing")


# ----------------------------------------------------------------------------- reproduce.py (C8)
def _reproduce_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("reproduce", SCRIPTS / "reproduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reproduce_compare_frames_matches_by_scenario_and_flags_differences():
    rep = _reproduce_module()
    old = pd.DataFrame({"day": ["d1", "d2", "d3"], "thin_seed": [0, 1, 2], "price_day": ["p1", "p2", "p3"],
                        "return": [-10.0, -20.0, -30.0], "unmet_kwh": [0.0, 1.0, 2.0]})
    new = old.iloc[[1, 0]].reset_index(drop=True)                  # a subset, in another order
    ok, worst, _ = rep.compare_frames(new, old, 1e-6)
    assert ok and worst == 0.0
    noisy = new.assign(unmet_kwh=new["unmet_kwh"] + 5e-6)             # float32-sized noise passes the default tol
    assert rep.compare_frames(noisy, old, 1e-4)[0]
    changed = new.assign(**{"return": new["return"] - 0.01})        # a real change fails
    ok, worst, col = rep.compare_frames(changed, old, 1e-4)
    assert not ok and col == "return"
    unknown = new.assign(day=["dX", "d1"])                          # a scenario the committed file lacks fails
    assert not rep.compare_frames(unknown, old, 1e-4)[0]


def test_reproduce_same_table_and_out_guard(tmp_path):
    rep = _reproduce_module()
    a = pd.DataFrame({"method": ["LLF", "SAC"], "return": [-19.4, -19.97]})
    a.to_csv(tmp_path / "a.csv", index=False)
    a.to_csv(tmp_path / "b.csv", index=False)
    assert rep.same_table(tmp_path / "a.csv", tmp_path / "b.csv", 1e-4)[0]
    a.assign(method=["LLF", "TD3"]).to_csv(tmp_path / "c.csv", index=False)
    assert not rep.same_table(tmp_path / "c.csv", tmp_path / "a.csv", 1e-4)[0]
    with pytest.raises(SystemExit):                                  # never writes into results/
        rep.main(["--quick", "--out", str(rep.RESULTS / "scratch")])


def test_reproduce_lp_results_may_differ_within_one_percent():
    rep = _reproduce_module()
    old = pd.DataFrame({"day": ["d1", "d2"], "thin_seed": [0, 1], "price_day": ["p1", "p2"], "return": [-20.0, -30.0],
                        "cost_eur_day": [9.0, 10.0], "unmet_kwh": [0.0, 0.0], "jain": [1.0, 1.0]})
    tie = old.assign(**{"return": [-20.2, -29.9]})                    # another optimal LP schedule: mean moves 0.2%
    assert not rep.compare_frames(tie, old, 1e-4)[0] and rep.solver_close(tie, old)
    worse = old.assign(unmet_kwh=[3.0, 0.0])                         # a real change is still caught
    assert not rep.solver_close(worse, old)


def test_reproduce_out_never_deletes_foreign_folders(tmp_path):
    rep = _reproduce_module()
    for bad in (rep.ROOT, rep.ROOT.parent, rep.RESULTS):                 # the repo, a folder above it, results/
        with pytest.raises(SystemExit):
            rep.prepare_out(bad)
    keep = tmp_path / "work"                                            # a folder with someone's files
    keep.mkdir()
    (keep / "notes.txt").write_text("mine")
    with pytest.raises(SystemExit):
        rep.prepare_out(keep)
    assert (keep / "notes.txt").read_text() == "mine"
    out = rep.prepare_out(tmp_path / "fresh")                            # new folder: made and marked
    (out / "old.txt").write_text("previous run")
    out = rep.prepare_out(out)                                          # its own earlier output: replaced
    assert (out / rep.MARKER).is_file() and not (out / "old.txt").exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert (rep.prepare_out(empty) / rep.MARKER).is_file()
