"""Owner: B. AB3 held-out guards: no test-input load before auth, C6 digest reused offline."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"script_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _forbid_held_out(monkeypatch, mod):
    def boom(*_a, **_k):
        raise AssertionError("held-out data loaded")

    monkeypatch.setattr(mod.io, "load_data", boom)
    monkeypatch.setattr(mod, "scenarios_for", boom)


def test_existing_outputs_skip_without_loading_held_out(tmp_path, monkeypatch):
    mod = load_script("b6_eval_ab3_test")
    runs = tmp_path / "runs"

    def fake_run_dir(algo, tag, seed, root=None):
        d = runs / algo / tag / f"seed{seed}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "test_summary.json").write_text("{}\n", encoding="utf-8")
        return d

    monkeypatch.setattr(mod.io, "run_dir", fake_run_dir)
    _forbid_held_out(monkeypatch, mod)
    assert mod.main(["--algos", "ppo", "--seeds", "0"]) == 0


def test_pending_authorization_refuses_before_held_out_load(tmp_path, monkeypatch):
    mod = load_script("b6_eval_ab3_test")
    auth = tmp_path / "ab3_held_out_authorization.json"
    auth.write_text(json.dumps({"status": "pending", "decision": "unconfirmed"}), encoding="utf-8")
    monkeypatch.setattr(mod, "AUTH_PATH", auth)
    runs = tmp_path / "runs"

    def fake_run_dir(algo, tag, seed, root=None):
        d = runs / algo / tag / f"seed{seed}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "best_model.zip").write_bytes(b"ckpt")
        return d

    monkeypatch.setattr(mod.io, "run_dir", fake_run_dir)
    _forbid_held_out(monkeypatch, mod)
    with pytest.raises(SystemExit, match="provisional"):
        mod.main(["--algos", "ppo", "--seeds", "0"])


def test_approved_authorization_loads_held_out_only_after_checks(tmp_path, monkeypatch):
    mod = load_script("b6_eval_ab3_test")
    auth = tmp_path / "ab3_held_out_authorization.json"
    auth.write_text(json.dumps({"status": "approved", "decision": "confirmed"}), encoding="utf-8")
    monkeypatch.setattr(mod, "AUTH_PATH", auth)
    runs = tmp_path / "runs"
    order = []

    def fake_run_dir(algo, tag, seed, root=None):
        order.append("outputs")
        d = runs / algo / tag / f"seed{seed}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "best_model.zip").write_bytes(b"ckpt")
        return d

    def load_data(*_a, **_k):
        order.append("load")
        raise SystemExit("stop-after-load")

    monkeypatch.setattr(mod.io, "run_dir", fake_run_dir)
    monkeypatch.setattr(mod.io, "load_data", load_data)
    with pytest.raises(SystemExit, match="stop-after-load"):
        mod.main(["--algos", "ppo", "--seeds", "0"])
    assert order == ["outputs", "load"]


def test_force_is_refused_before_held_out_load(monkeypatch):
    mod = load_script("b6_eval_ab3_test")
    _forbid_held_out(monkeypatch, mod)
    with pytest.raises(SystemExit, match="write-once"):
        mod.main(["--force"])


def test_offline_provenance_reuses_c6_manifest_digest(tmp_path, monkeypatch):
    mod = load_script("b6_analysis")
    root = tmp_path / "repo"
    results = root / "results"
    (results / "test").mkdir(parents=True)
    (results / "b6").mkdir()
    digest = "f332af5b85e395924b2471bd6fb6d76586ebefc85782d6f07b997747643e2229"
    (results / "test" / "test_run.json").write_text(json.dumps({
        "code_commit": "9a828844838b6efda86a67d56dc7de6f5a63599a",
        "commit_source": "test",
        "scenarios_file": "scenarios_test.json",
        "scenarios_sha256": digest,
        "n_scenarios": 460,
        "data_source": "real",
        "status": "done",
    }), encoding="utf-8")
    (results / "b6" / "ab3_held_out_authorization.json").write_text(json.dumps({
        "status": "pending",
        "decider": "Raghad (Member C)",
        "decision": "unconfirmed",
        "disposition": "awaiting confirmation",
        "provisional": True,
        "recorded_by": "Clara (Member B)",
        "recorded_utc": "2026-12-07T19:11:00+00:00",
    }), encoding="utf-8")
    monkeypatch.setattr(mod, "RESULTS", results)
    monkeypatch.setattr(mod.io, "REPO_ROOT", root)

    def sha(path):
        if Path(path).name == "scenarios_test.json":
            raise AssertionError("raw test inputs were read")
        return "0" * 64

    monkeypatch.setattr(mod, "_file_sha256", sha)
    mod.write_ab3_provenance()
    payload = json.loads((results / "b6" / "ab3_test_provenance.json").read_text(encoding="utf-8"))
    assert payload["scenario_manifest"]["sha256_lf"] == digest
    assert payload["scenario_manifest"]["path"] == "data/scenarios_test.json"
    assert payload["scenario_manifest"]["digest_source"] == "results/test/test_run.json scenarios_sha256"
    assert payload["c6_recovery"]["scenarios_sha256"] == digest
    assert payload["authorization"]["decision"] == "unconfirmed"
    assert payload["authorization"]["official"] is False
    assert payload["authorization"]["provisional"] is True
