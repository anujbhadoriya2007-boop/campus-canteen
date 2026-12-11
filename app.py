import json
from datetime import date

import pandas as pd
import streamlit as st

from pipeline import predict, run

st.set_page_config(page_title="Campus Canteen", layout="centered")
st.title("Campus canteen forecast")
st.caption("Lunch planning for teaching days · Simulated campus data")
runs, evaluation = run()
forecast, training = st.tabs(["Plan lunch", "Model training"])
with training:
    st.subheader("Compare model versions")
    st.write("The baseline predicts historical median sales. Train a linear model using 80 historical days and 5 additional days. Both models are scored on the same 20 later days.")
    if st.button("Train with the new week"):
        runs, evaluation = run(train=True)
        latest = runs.iloc[-1]
        st.success(f"Batch processed. Version {latest.version} " +
                   ("passed the promotion check." if latest.promoted else "was kept out of production."))
    st.caption("Lower mean absolute error wins. Replaying the same data reuses its recorded result.")
    st.dataframe(runs[["version", "model", "days", "mae", "promoted"]].rename(columns={
        "days": "Training days", "mae": "Average error (plates)", "promoted": "Passed at release"}).astype({"Passed at release": bool}), hide_index=True)
    with st.expander("Inspect training and evaluation fingerprints"):
        st.dataframe(runs[["version", "train_hash", "eval_hash"]], hide_index=True)
active = runs[runs.promoted == 1].iloc[-1]
weights = json.loads(active.weights)
with forecast:
    st.subheader("How many lunch plates should we prepare?")
    weekday = st.selectbox("Teaching day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
    attendance = st.slider("Expected attendance", 230, 760, 500)
    event = st.checkbox("Campus event")
    day = date(2026, 12, 7) + pd.Timedelta(days=["Monday","Tuesday","Wednesday","Thursday","Friday"].index(weekday))
    row = pd.DataFrame({"date": pd.to_datetime([day]), "attendance": [attendance], "event": [int(event)]})
    st.metric("Forecast lunch plates", int(predict(weights, row)[0]))
    st.caption(f"Serving v{active.version} · {active.model} · Average evaluation error {active.mae:.1f} plates")
    chart = evaluation.set_index("date")[["plates"]].rename(columns={"plates":"Actual"})
    chart["Forecast"] = predict(weights, evaluation)
    st.line_chart(chart)
