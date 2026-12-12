import json
import os
import sys

# Ensure joblib can resolve CreditRiskPreprocessor from src/preprocess.py
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

st.set_page_config(
    page_title="Credit Default Risk & SHAP Explainability",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    pipe = joblib.load("models/credit_risk_pipeline.joblib")
    with open("models/metadata.json") as f:
        meta = json.load(f)
    explainer = shap.TreeExplainer(pipe.named_steps["clf"])
    return pipe, meta, explainer


pipe, meta, explainer = load_artifacts()
opt_t = meta["optimal_threshold"]
review_low = round(opt_t * 0.65, 3)

PRESETS = {
    "Typical / Borderline Applicant": {
        "util": 0.45, "age": 38, "p30": 1, "p60": 0, "p90": 0,
        "debt_ratio": 0.38, "income": 5500, "open_lines": 8, "real_estate": 1, "deps": 2,
    },
    "Low-Risk Prime Applicant": {
        "util": 0.10, "age": 52, "p30": 0, "p60": 0, "p90": 0,
        "debt_ratio": 0.22, "income": 11000, "open_lines": 9, "real_estate": 2, "deps": 1,
    },
    "High-Risk Delinquent Applicant": {
        "util": 0.96, "age": 29, "p30": 3, "p60": 2, "p90": 1,
        "debt_ratio": 0.78, "income": 2800, "open_lines": 4, "real_estate": 0, "deps": 3,
    },
}

st.title("Credit Default Risk Prediction & SHAP Explainability")
st.caption(
    f"Calibrated LightGBM Pipeline | Holdout ROC-AUC: {meta['test_roc_auc']:.4f} | "
    f"PR-AUC: {meta['test_pr_auc']:.4f} | Brier Score: {meta['test_brier']:.4f} | "
    f"Cost-Optimal Cutoff: {opt_t:.1%}"
)

tab_score, tab_perf = st.tabs(["Live Applicant Scorer (SHAP)", "Portfolio Performance & Global SHAP"])

with tab_score:
    with st.sidebar:
        st.header("Borrower Profile")
        preset_name = st.selectbox("Quick Demo Preset", list(PRESETS.keys()))
        p = PRESETS[preset_name]
        k = preset_name  # Resets sliders cleanly when switching presets

        util = st.slider("Revolving Credit Utilisation", 0.0, 1.5, float(p["util"]), 0.01, key=f"u_{k}")
        age = st.slider("Borrower Age", 18, 95, int(p["age"]), 1, key=f"a_{k}")
        income_missing = st.checkbox("Monthly Income Missing (Not Reported)", value=False, key=f"im_{k}")
        income = st.number_input(
            "Monthly Income ($)", min_value=0, max_value=50000, value=int(p["income"]),
            step=250, disabled=income_missing, key=f"inc_{k}"
        )
        debt_ratio = st.slider("Debt-to-Income Ratio", 0.0, 2.0, float(p["debt_ratio"]), 0.01, key=f"dr_{k}")

        st.subheader("Past-Due History (Last 2 Years)")
        p30 = st.number_input("30–59 Days Past Due", 0, 15, int(p["p30"]), key=f"p30_{k}")
        p60 = st.number_input("60–89 Days Past Due", 0, 15, int(p["p60"]), key=f"p60_{k}")
        p90 = st.number_input("90+ Days Late", 0, 15, int(p["p90"]), key=f"p90_{k}")

        st.subheader("Credit Lines & Household")
        open_lines = st.slider("Open Credit Lines & Loans", 0, 35, int(p["open_lines"]), key=f"ol_{k}")
        real_estate = st.slider("Real Estate Loans / Lines", 0, 10, int(p["real_estate"]), key=f"re_{k}")
        deps = st.slider("Number of Dependents", 0, 10, int(p["deps"]), key=f"dep_{k}")

    row = pd.DataFrame(
        [
            {
                "RevolvingUtilizationOfUnsecuredLines": util,
                "age": age,
                "NumberOfTime30-59DaysPastDueNotWorse": p30,
                "DebtRatio": debt_ratio,
                "MonthlyIncome": np.nan if income_missing else float(income),
                "NumberOfOpenCreditLinesAndLoans": open_lines,
                "NumberOfTimes90DaysLate": p90,
                "NumberRealEstateLoansOrLines": real_estate,
                "NumberOfTime60-89DaysPastDueNotWorse": p60,
                "NumberOfDependents": float(deps),
            }
        ]
    )

    pd_prob = float(pipe.predict_proba(row)[0, 1])

    if pd_prob >= opt_t:
        decision, color = "DECLINE (High Risk)", "inverse"
    elif pd_prob >= review_low:
        decision, color = "MANUAL REVIEW (Borderline)", "off"
    else:
        decision, color = "APPROVE (Low Risk)", "normal"

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted 2-Yr Default Probability (PD)", f"{pd_prob:.2%}")
    c2.metric("Cost-Optimal Decline Threshold (t*)", f"{opt_t:.1%}", delta=f"{pd_prob - opt_t:+.2%} vs cutoff", delta_color="inverse")
    c3.metric("Underwriting Decision", decision)

    st.divider()
    st.subheader("Local SHAP Explanation — Why did the model output this score?")

    X_trans = pipe.named_steps["prep"].transform(row)
    shap_exp = explainer(X_trans)
    if shap_exp.values.ndim == 3:
        shap_exp = shap_exp[:, :, 1]

    col_chart, col_table = st.columns([1.6, 1.0])
    with col_chart:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        shap.plots.waterfall(shap_exp[0], max_display=10, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)
        plt.close("all")

    with col_table:
        contrib = pd.DataFrame(
            {
                "Feature": X_trans.columns,
                "Processed Value": np.round(X_trans.iloc[0].values, 3),
                "SHAP (Log-Odds)": np.round(shap_exp.values[0], 4),
            }
        )
        contrib["Direction"] = np.where(contrib["SHAP (Log-Odds)"] > 0, "Increases Risk", "Reduces Risk")
        contrib = contrib.reindex(contrib["SHAP (Log-Odds)"].abs().sort_values(ascending=False).index)
        st.markdown("**Top Adverse / Mitigating Drivers**")
        st.dataframe(contrib.head(8), use_container_width=True, hide_index=True)

with tab_perf:
    st.subheader("Holdout Evaluation & Calibration")
    if os.path.exists("assets/model_evaluation.png"):
        st.image("assets/model_evaluation.png", use_container_width=True)

    st.subheader("Global Portfolio Risk Drivers (SHAP Beeswarm)")
    if os.path.exists("assets/shap_summary.png"):
        st.image("assets/shap_summary.png", use_container_width=True)

    st.subheader("5-Fold Stratified CV Benchmark")
    st.dataframe(pd.DataFrame(meta["cv_summary"]), use_container_width=True, hide_index=True)
