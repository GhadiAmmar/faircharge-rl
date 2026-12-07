"""Day-replay animation and Streamlit demo.

Owner: B (task B5). Contracts: Team Playbook v2.1, Section 3.

One row per port (bar = kWh delivered vs requested, colour = laxity), a power-allocation strip, the price
curve with a moving cursor, running cost and Jain. Input: any run folder or rule. Export MP4/GIF.

    streamlit run app/replay.py
    python -m faircharge.demo.export_clip --source results/runs/ppo/main/seed3 --scenario 0 --out results/figures/replay_demo.mp4
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from faircharge.demo.replay_core import (  # noqa: E402
    export_mp4,
    make_env,
    record_day,
    render_frame,
    resolve_policy,
)
from faircharge.eval.methods import scenarios_for  # noqa: E402
from faircharge.utils import io  # noqa: E402

st.set_page_config(page_title="FairCharge replay", layout="wide")
st.title("FairCharge day replay")
st.caption("B5 demo — validation scenarios only. Reads a trained run folder or a rule baseline.")

with st.sidebar:
    source = st.text_input("Run folder or rule", value="results/runs/ppo/main/seed3")
    scen_idx = st.number_input("Scenario index (0..449)", min_value=0, max_value=449, value=0, step=1)
    load = st.button("Load day", type="primary")
    do_export = st.button("Export clip")


@st.cache_resource(show_spinner=False)
def _data():
    return io.load_data("real")


if load:
    try:
        sessions, prices, _ = _data()
        policy, mode, run_dir = resolve_policy(source)
        env = make_env(run_dir, mode, sessions, prices)
        scenarios, scen_src = scenarios_for("val", sessions, prices)
        scenario = scenarios[int(scen_idx) % len(scenarios)]
        with st.spinner(f"Rolling out ({scen_src})…"):
            rec = record_day(policy, env, scenario)
        st.session_state["rec"] = rec
        st.session_state["source"] = source
    except Exception as exc:
        st.error(f"Failed to load: {exc}")
        st.stop()

if "rec" not in st.session_state:
    st.info("Choose a run folder or rule, then click **Load day**.")
    st.stop()

rec = st.session_state["rec"]
s = rec["summary"]
sc = rec["scenario"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Return", f"{s['return']:.2f}")
c2.metric("Cost (EUR)", f"{s['cost_eur']:.2f}")
c3.metric("Unmet (kWh)", f"{s['unmet_kwh']:.2f}")
c4.metric("Jain", f"{s['jain']:.3f}")
c5.metric("Blocked", f"{s['blocked']}")
st.write(
    f"day `{sc['day']}` · thin_seed `{sc['thin_seed']}` · price_day `{sc['price_day']}` · "
    f"source `{st.session_state.get('source', source)}`"
)

t = st.slider("Timestep", 0, max(0, len(rec["frames"]) - 1), 0)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
render_frame(rec, t, axes[0], axes[1], axes[2])
st.pyplot(fig, clear_figure=True)
plt.close(fig)

if do_export:
    out = ROOT / "results" / "figures" / "replay_demo.mp4"
    path = export_mp4(rec, out)
    st.success(f"Wrote {path}")
    st.download_button("Download clip", data=path.read_bytes(), file_name=path.name)
