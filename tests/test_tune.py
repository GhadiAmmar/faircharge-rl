"""Owner: A. Equal-budget tuning: the draw, the configs it writes, the table and the chosen config."""
import json
import shutil
from pathlib import Path

import pytest
import yaml

from faircharge.rl import tune
from faircharge.utils import io

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A throwaway copy of configs/ so the draw does not touch the real repo."""
    shutil.copytree(REPO / "configs", tmp_path / "configs")
    shutil.rmtree(tmp_path / "configs" / "algos" / "tune", ignore_errors=True)
    (tmp_path / "configs" / "algos" / "d3qn_tuned.yaml").unlink(missing_ok=True)
    monkeypatch.setattr(io, "REPO_ROOT", tmp_path)
    return tmp_path


def test_draw_is_deterministic_distinct_and_inside_the_space():
    space = yaml.safe_load((REPO / "configs" / "search" / "d3qn.yaml").read_text())
    a, b = tune.draw(space, 8), tune.draw(space, 8)
    assert a == b and len(a) == 8
    assert len({json.dumps(c, sort_keys=True) for c in a}) == 8          # no duplicates
    for combo in a:
        assert set(combo) == set(space)
        assert all(combo[k] in space[k] for k in space)
    assert tune.draw(space, 8, seed=1) != a
    with pytest.raises(ValueError):
        tune.draw(space, 1000)


def test_set_key_handles_dotted_keys_without_touching_the_base():
    base = {"exploration": {"eps_start": 1.0, "eps_end": 0.05, "fraction": 0.3}}
    cfg = {**base}
    tune.set_key(cfg, "exploration.fraction", 0.4)
    assert cfg["exploration"] == {"eps_start": 1.0, "eps_end": 0.05, "fraction": 0.4}
    assert base["exploration"]["fraction"] == 0.3


def test_draw_writes_configs_once_and_they_load_in_d3qn(repo):
    paths = tune.make_configs("d3qn")
    assert len(paths) == tune.budget()["tune_configs"] == 8
    for p in paths:
        cfg = yaml.safe_load(p.read_text())
        assert cfg["algo"] == "d3qn" and cfg["action_mode"] == "meta"
        assert cfg["exploration"]["eps_start"] == 1.0                  # base keys kept around the drawn one
        pytest.importorskip("torch")
        from faircharge.rl.d3qn import resolve_config
        resolve_config(cfg, 0.99)                                       # every drawn config is valid for D3QN
    with pytest.raises(SystemExit, match="already has drawn configs"):
        tune.make_configs("d3qn")


def fake_run(root, tag, ret, unmet, evaluator="eval.evaluate", data_source="real"):
    run = root / "results" / "runs" / "d3qn" / tag / "seed0"
    run.mkdir(parents=True, exist_ok=True)
    (run / "val_summary.json").write_text(json.dumps({
        "val_return": ret, "val_unmet_kwh": unmet, "val_cost_eur": 10.0, "val_jain": 0.97,
        "best_env_step": 100000, "env_steps": 100000, "wallclock_min": 9.0, "evaluator": evaluator}))
    (run / "config.yaml").write_text(yaml.safe_dump({"data_source": data_source, "git_hash": "abc"}))


def test_table_ranks_by_return_then_unmet_and_skips_unusable_runs(repo):
    tune.make_configs("d3qn")
    fake_run(repo, "tune_0", -25.0, 15.0)
    fake_run(repo, "tune_1", -24.0, 16.0)
    fake_run(repo, "tune_2", -24.0, 12.0)                               # same return, less unmet: wins
    fake_run(repo, "tune_3", -10.0, 1.0, evaluator="harness quick rollout")
    fake_run(repo, "tune_4", -11.0, 1.0, data_source="fixture")
    for i in (5, 6):
        fake_run(repo, f"tune_{i}", -30.0 - i, 20.0)
    table = tune.build_table("d3qn")                                    # tune_7 has no run: "missing"
    status = dict(zip(table["tag"], table["status"]))
    assert status["tune_7"] == "missing" and status["tune_4"] == "fixture data"
    assert status["tune_3"].startswith("not scored by eval.evaluate")
    ranked = table.dropna(subset=["rank"]).sort_values("rank")["tag"].tolist()
    assert ranked[:3] == ["tune_2", "tune_1", "tune_0"]
    tune.write_table("d3qn", table)
    assert (repo / "results" / "tables" / "tune_d3qn.md").read_text().startswith("| tag |")
    chosen = tune.choose("d3qn", table)
    text = chosen.read_text()
    assert text.startswith("# Chosen by") and "tune_2" in text.splitlines()[0]
    assert yaml.safe_load(text) == yaml.safe_load((repo / "configs/algos/tune/d3qn/tune_2.yaml").read_text())
