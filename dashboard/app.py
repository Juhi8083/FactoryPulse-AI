import random
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from langgraph.types import Command

sys.path.append("src")
from agent import build_app
from preprocessing import load_data, split_data

ALERT_AT = 0.3

st.set_page_config(page_title="FactoryPulse AI", page_icon="🏭", layout="wide")

st.markdown("<style>" + Path("dashboard/style.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)

_, _, X_test, _, _, y_test = split_data(load_data())
model = joblib.load("models/failure_model.joblib")
anomaly = joblib.load("models/anomaly_model.joblib")


@st.cache_resource
def get_agent():
    return build_app()


agent = get_agent()

for key in ("alerts", "history"):
    if key not in st.session_state:
        st.session_state[key] = []

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Simulation")
    n_readings = st.slider("Number of readings", 10, 60, 30)
    delay = st.slider("Seconds per reading", 0.1, 1.5, 0.5, step=0.1)
    demo_mode = st.checkbox("Demo mode", value=True)
    st.caption("Demo mode: about 1 in 5 readings is taken from real failure rows "
               "so alerts appear often. Real alerts would be rarer.")
    start = st.button("▶ Start simulation", type="primary")
    st.divider()
    st.caption(f"Alert when failure risk is at least {ALERT_AT:.0%}.")
    st.caption("Data: AI4I 2020 (synthetic). SOPs: samples for this demo.")

st.title("🏭 FactoryPulse AI")
st.caption("Predictive maintenance demo with a human-approved maintenance workflow. "
           "Simulated readings, not real machines.")

tab_live, tab_reports, tab_model = st.tabs(
    ["📈 Live monitor", "📝 Maintenance reports", "🧠 Model and limits"])


def render(history, area):
    table = pd.DataFrame(history)
    with area.container():
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Readings", len(table))
        k2.metric("Alerts", int((table["Status"] == "ALERT").sum()))
        k3.metric("Unusual readings", int((table["Unusual"] == "Yes").sum()))
        k4.metric("Highest risk", f"{table['Risk %'].max():.1f}%")

        latest = table.groupby("Machine").tail(1).sort_values("Machine")
        for col, (_, r) in zip(st.columns(len(latest)), latest.iterrows()):
            icon = "🔴" if r["Status"] == "ALERT" else "🟡" if r["Unusual"] == "Yes" else "🟢"
            with col.container(border=True):
                st.markdown(f"**{icon} {r['Machine']}**")
                st.markdown(f"<span class='pill {'pill-red' if r['Status'] == 'ALERT' else 'pill-amber' if r['Unusual'] == 'Yes' else 'pill-green'}'>{'ALERT' if r['Status'] == 'ALERT' else 'UNUSUAL' if r['Unusual'] == 'Yes' else 'OK'}</span> &nbsp; **{r['Risk %']}%**", unsafe_allow_html=True)
                st.caption(f"Torque {r['Torque']} Nm · Wear {r['Tool wear']} min")

        st.caption("Failure risk % per reading")
        st.line_chart(table["Risk %"], height=240)

        shown = table.iloc[::-1].copy()
        shown["Status"] = shown["Status"].map({"ALERT": "🔴 ALERT", "OK": "🟢 OK"})
        st.dataframe(
            shown, hide_index=True,
            column_config={"Risk %": st.column_config.ProgressColumn(
                "Risk %", min_value=0, max_value=100, format="%.1f")})


with tab_live:
    screen = st.empty()
    if start:
        st.session_state.history = []
        st.session_state.alerts = []
        st.session_state.pop("pending", None)
        st.session_state.pop("done", None)
        for i in range(n_readings):
            pool = X_test[y_test == 1] if demo_mode and random.random() < 0.2 else X_test
            reading = pool.sample(1)
            risk = float(model.predict_proba(reading)[0, 1])
            unusual = -anomaly["model"].score_samples(reading)[0] > anomaly["threshold"]
            row = {
                "Machine": f"M-{101 + i % 5}",
                "Torque": float(reading["torque"].iloc[0]),
                "Tool wear": float(reading["tool_wear"].iloc[0]),
                "Risk %": round(risk * 100, 1),
                "Status": "ALERT" if risk >= ALERT_AT else "OK",
                "Unusual": "Yes" if unusual else "No",
            }
            st.session_state.history.append(row)
            if row["Status"] == "ALERT":
                st.session_state.alerts.append(row)
            render(st.session_state.history, screen)
            time.sleep(delay)
    elif st.session_state.history:
        render(st.session_state.history, screen)
    else:
        st.info("Press **Start simulation** in the sidebar to begin.")

with tab_reports:
    if not st.session_state.alerts:
        st.info("No alerts yet. Run the simulation first.")
    else:
        alert = st.selectbox(
            "Choose an alert", st.session_state.alerts,
            format_func=lambda a: f"{a['Machine']} | risk {a['Risk %']}% | "
                                  f"torque {a['Torque']} | wear {a['Tool wear']}")
        if st.button("Generate report"):
            st.session_state.thread = {
                "configurable": {"thread_id": f"{alert['Machine']}-{time.time()}"}}
            with st.spinner("Agent is analysing the alert..."):
                result = agent.invoke(
                    {"machine": alert["Machine"], "torque": alert["Torque"],
                     "wear": alert["Tool wear"], "risk": alert["Risk %"]},
                    st.session_state.thread)
            st.session_state.pending = result["__interrupt__"][0].value["report"]
            st.session_state.done = None

    if st.session_state.get("pending"):
        with st.container(border=True):
            st.text(st.session_state.pending)
        st.warning("No action is taken until a technician approves or rejects this report.")
        c1, c2, _ = st.columns([1, 1, 4])
        choice = ("approve" if c1.button("✅ Approve", type="primary")
                  else "reject" if c2.button("❌ Reject") else None)
        if choice:
            final = agent.invoke(Command(resume=choice), st.session_state.thread)
            st.session_state.pending = None
            st.session_state.done = f"{final['decision'].capitalize()}. Saved to {final['saved_to']}"
            st.rerun()

    if st.session_state.get("done"):
        st.success(st.session_state.done)

    for label in ("approved", "rejected"):
        files = sorted(Path("reports", label).glob("*.txt"), reverse=True)
        if files:
            with st.expander(f"{label.capitalize()} reports ({len(files)})"):
                for f in files[:5]:
                    st.markdown(f"**{f.name}**")
                    st.text(f.read_text(encoding="utf-8"))

with tab_model:
    st.subheader("Test results (2000 readings, 68 failures)")
    st.table(pd.DataFrame({
        "Model": ["XGBoost (threshold 0.3)", "Isolation Forest"],
        "Failures caught": ["46 / 68", "13 / 68"],
        "False alarms": ["19", "107"],
        "Precision": ["0.708", "0.108"],
        "Recall": ["0.676", "0.191"],
    }))
    st.caption("Isolation Forest never sees failure labels, so it is shown only as an "
               "'unusual reading' signal.")
    shap_img = Path("reports/shap_summary.png")
    if shap_img.exists():
        st.subheader("What drives the risk (SHAP)")
        st.image(str(shap_img))
    st.subheader("Limits")
    st.markdown(
        "- Data is synthetic (AI4I 2020); SOPs are samples written for this demo.\n"
        "- The model misses about a third of failures at this threshold.\n"
        "- The copilot uses a small local model, so always check the cited source.\n"
        "- Nothing is executed automatically; a technician decides.")

