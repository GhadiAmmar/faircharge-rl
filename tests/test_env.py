"""Owner: A. check_env passes; energy bookkeeping (delivered = sum p*dt); physics limits; same seed -> same episode."""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from faircharge.env import obs as O
from faircharge.env.ev_env import EVChargeEnv
from faircharge.env.fixtures import busy_days, busy_prices, three_car_day, two_peak_prices
from faircharge.utils.config import EnvConfig

MODES = ("priority", "meta", "power")


def make_env(mode="priority", cfg=None, busy=True, seed=0):
    cfg = cfg or EnvConfig()
    if busy:
        return EVChargeEnv(cfg, busy_days(), busy_prices(), "train", action_mode=mode, seed=seed)
    return EVChargeEnv(cfg, three_car_day(), two_peak_prices(), "train", action_mode=mode, seed=seed)


def run_episode(env, seed=0, policy=None):
    obs, info = env.reset(seed=seed)
    env.action_space.seed(seed)
    steps, done = [], False
    while not done:
        action = policy(obs, env) if policy else env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        assert not truncated
        steps.append((reward, info))
    return steps


@pytest.mark.parametrize("mode", MODES)
def test_check_env(mode):
    check_env(make_env(mode), skip_render_check=True)


@pytest.mark.parametrize("mode", MODES)
def test_physics_and_energy_bookkeeping(mode):
    env = make_env(mode)
    cfg = env.cfg
    steps = run_episode(env)
    assert len(steps) == cfg.steps_per_day
    for _, info in steps:
        p = info["power_kw"]
        assert p.sum() <= cfg.p_max_kw + 1e-9                     # station limit
        assert np.all((p >= 0) & (p <= cfg.rate_kw + 1e-9))       # port limit
        assert info["energy_kwh"] == pytest.approx(p.sum() * cfg.dt_h)
    log = env.episode_log()
    assert np.all(log["delivered_kwh"] <= log["req_kwh"] + 1e-9)  # nobody is overcharged
    total_delivered = sum(info["energy_kwh"] for _, info in steps)
    assert log["delivered_kwh"].sum() == pytest.approx(total_delivered)
    admitted = log[~log["blocked"]]
    unmet = (admitted["req_kwh"] - admitted["delivered_kwh"]).clip(lower=0).sum()
    assert sum(info["unmet_kwh_departed"] for _, info in steps) == pytest.approx(unmet)


def test_reward_terms_add_up():
    for reward, info in run_episode(make_env()):
        assert reward == pytest.approx(sum(info["reward_terms"].values()))


def test_same_seed_same_episode():
    a = [r for r, _ in run_episode(make_env(), seed=3)]
    b = [r for r, _ in run_episode(make_env(), seed=3)]
    c = [r for r, _ in run_episode(make_env(), seed=4)]
    assert a == b
    assert a != c


def test_three_car_day_full_power_serves_everyone():
    env = make_env(busy=False)
    full = np.ones(env.action_space.shape, dtype=np.float32)
    steps = run_episode(env, policy=lambda obs, e: full)
    log = env.episode_log()
    np.testing.assert_allclose(log["delivered_kwh"], log["req_kwh"])
    assert sum(i["unmet_kwh_departed"] for _, i in steps) == pytest.approx(0.0)
    # laxity on arrival: c1 4 h - 10/7 h = 2.6 h, c2 9 h - 20/7 h = 6.1 h, c3 1 h - 5/7 h = 0.3 h (< 2 h: urgent)
    assert list(log["urgent"]) == [False, False, True]


def test_pause_leaves_everything_unmet():
    env = make_env("meta", busy=False)
    steps = run_episode(env, policy=lambda obs, e: 0)
    assert sum(i["energy_kwh"] for _, i in steps) == 0.0
    assert sum(i["unmet_kwh_departed"] for _, i in steps) == pytest.approx(35.0)   # 10 + 20 + 5 kWh


def test_slots_sorted_by_laxity_and_llf_serves_urgent_car_first():
    env = make_env("meta", busy=False)
    env.reset(seed=0)
    for _ in range(36):                                   # step 36 = 09:00: all three cars plugged in
        env.step(0)
    tab = env.ev_table()
    assert tab[:3, O.OCC].tolist() == [1, 1, 1]
    assert np.all(np.diff(tab[:3, O.LAXITY_H]) >= 0)      # slot 0 is the most urgent car
    _, _, _, _, info = env.step(1)                        # LLF at 25% = 12.5 kW
    p = info["power_kw"]
    assert p[0] == pytest.approx(7.0) and p[1] == pytest.approx(5.5) and p[2] == 0.0


def test_blocked_arrivals_when_all_ports_are_busy():
    sessions = busy_days(n_days=1, cars_per_day=20)
    sessions["arr_step"], sessions["dep_step"], sessions["est_dep_step"] = 40, 60, 60
    env = EVChargeEnv(EnvConfig(), sessions, busy_prices(n_days=1), "train", action_mode="meta", seed=0)
    env.reset()
    blocked = sum(env.step(0)[4]["blocked"] for _ in range(40))
    log = env.episode_log()
    assert blocked == 4
    assert log["blocked"].sum() == 4                      # 20 cars, 16 ports


def test_power_mode_overload_is_scaled_and_penalised():
    cfg = EnvConfig(overload_penalty=1.0)
    sessions = busy_days(n_days=1, cars_per_day=16)
    sessions["arr_step"], sessions["dep_step"], sessions["est_dep_step"] = 40, 60, 60
    sessions["req_kwh"] = 30.0
    env = EVChargeEnv(cfg, sessions, busy_prices(n_days=1), "train", action_mode="power", seed=0)
    env.reset()
    for _ in range(40):                                   # step 40: all 16 cars plugged in
        env.step(np.zeros(16, dtype=np.float32))
    _, reward, _, _, info = env.step(np.full(16, 7.0, dtype=np.float32))   # asks for 112 kW
    assert info["power_kw"].sum() == pytest.approx(cfg.p_max_kw)             # physically capped at 50 kW
    assert info["overload_kw"] == pytest.approx(16 * 7.0 - cfg.p_max_kw)
    assert info["reward_terms"]["overload"] == pytest.approx(-(16 * 7.0 - cfg.p_max_kw) / cfg.p_max_kw)
    assert reward == pytest.approx(sum(info["reward_terms"].values()))


def test_reward_scale_uses_the_days_mean_price():
    env = make_env()
    env.reset(seed=0)
    assert env.c_ref == pytest.approx(env._price.mean() * env.cfg.p_max_kw * env.cfg.dt_h)
    assert env.c_ref > 0


def test_config_rejects_bad_values():
    with pytest.raises(ValueError):
        EnvConfig(thin_q=0.0)
    with pytest.raises(ValueError):
        EnvConfig(sort_slots_by="random")


def test_preference_conditioning_appends_weights():
    env = make_env(cfg=EnvConfig(pref_cond=True))
    obs, _ = env.reset(seed=0, options={"weights": (2.0, 6.0, 0.5)})
    assert obs.shape == (124,)
    np.testing.assert_allclose(obs[O.PREF_WEIGHTS], [1.0, 1.0, 0.25])
