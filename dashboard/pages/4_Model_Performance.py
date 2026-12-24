"""
dashboard/pages/4_Model_Performance.py
=========================================
Page 4 — Model Performance
ROC curve, PR curve, confusion matrix, feature importance.
"""

import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    average_precision_score, precision_recall_curve, roc_auc_score, roc_curve,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dashboard.common import SETUP_HINT, get_evaluation, get_model
from src.predict import predict_pd
from src.train import FIG_DIR, TEST_PATH, calibration_table

MODEL_COLORS = {
    "Logistic Regression": "#1565C0",
    "Decision Tree": "#E65100",
    "Random Forest": "#2E7D32",
    "XGBoost": "#6A1B9A",
}


@st.cache_data(show_spinner="Scoring held-out loans …")
def score_test_sample(n: int = 30_000):
    """Every model's predictions on a random sample of the held-out test set."""
    df = pd.read_csv(TEST_PATH)
    df = df.sample(min(n, len(df)), random_state=42)
    probs = {}
    for name in MODEL_COLORS:
        model = get_model(name.lower().replace(" ", "_"))
        if model is not None:
            probs[name] = predict_pd(model, df)
    return probs, df["default"].to_numpy()


def thin(*arrays, points: int = 400):
    """Keep the chart light: evenly pick points along a curve."""
    idx = np.linspace(0, len(arrays[0]) - 1, min(points, len(arrays[0]))).astype(int)
    return [a[idx].tolist() for a in arrays]


def style(fig, x_title, y_title):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e6edf3", height=480, legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title=x_title, gridcolor="#21262d"),
        yaxis=dict(title=y_title, gridcolor="#21262d"),
    )
    st.plotly_chart(fig, width="stretch")


# ── Page ────────────────────────────────────────
st.markdown("<h1>📈 Model Performance</h1>", unsafe_allow_html=True)
evaluation = get_evaluation()
if not evaluation or not os.path.exists(TEST_PATH):
    st.warning(SETUP_HINT)
    st.stop()
eval_res = evaluation["results"]
default_rate = evaluation["default_rate"]

st.markdown(
    f"> ⚠️ **Note**: with a {default_rate:.0%} default rate, a model that predicts "
    f"'no default' for everyone is already {1 - default_rate:.0%} accurate. "
    "ROC-AUC, PR-AUC and calibration are used instead."
)

# ── Metrics ─────────────────────────────────────
st.subheader("Test-Set Metrics")
res_df = pd.DataFrame(eval_res).sort_values("roc_auc_val", ascending=False)
metrics = res_df[["model", "roc_auc", "pr_auc", "f1_opt", "precision", "recall", "brier",
                  "opt_threshold"]]
metrics.columns = ["Model", "ROC-AUC", "PR-AUC", "F1", "Precision", "Recall", "Brier", "Threshold"]
st.dataframe(metrics.style.format("{:.4f}", subset=metrics.columns[1:-1]).format(
    "{:.2f}", subset=["Threshold"]),
             width="stretch", hide_index=True)

st.subheader("Overfitting and Calibration Checks")
checks = res_df[["model", "roc_auc_train", "roc_auc_val", "roc_auc", "overfit_gap",
                 "mean_predicted_pd", "actual_default_rate"]]
checks.columns = ["Model", "Train AUC", "Validation AUC", "Test AUC", "Train − Test",
                  "Mean Predicted PD", "Actual Default Rate"]
st.dataframe(checks.style.format("{:.4f}", subset=checks.columns[1:5]).format(
    "{:.2%}", subset=checks.columns[5:]),
    width="stretch", hide_index=True)
st.divider()

# ── Curves ───────────────────────────────────────
probs, y_test = score_test_sample()
st.caption(f"Curves use a random sample of {len(y_test):,} held-out test loans.")
tab_roc, tab_pr, tab_cal = st.tabs(["ROC Curve", "Precision-Recall Curve", "Calibration"])

with tab_roc:
    fig = go.Figure()
    for name, p in probs.items():
        fpr, tpr = thin(*roc_curve(y_test, p)[:2])
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line_color=MODEL_COLORS[name],
                                 name=f"{name} (AUC={roc_auc_score(y_test, p):.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                             line=dict(color="#555", dash="dash")))
    style(fig, "False Positive Rate", "True Positive Rate")

with tab_pr:
    fig = go.Figure()
    for name, p in probs.items():
        prec, rec = thin(*precision_recall_curve(y_test, p)[:2])
        fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", line_color=MODEL_COLORS[name],
                                 name=f"{name} (PR-AUC={average_precision_score(y_test, p):.3f})"))
    fig.add_hline(y=float(y_test.mean()), line_dash="dash", line_color="#555")
    style(fig, "Recall", "Precision")

with tab_cal:
    fig = go.Figure()
    for name, p in probs.items():
        cal = calibration_table(y_test, p)
        fig.add_trace(go.Scatter(x=cal["predicted"], y=cal["actual"], mode="lines+markers",
                                 name=name, line_color=MODEL_COLORS[name]))
    top = max(float(p.max()) for p in probs.values())
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="Perfect",
                             line=dict(color="#555", dash="dash")))
    style(fig, "Predicted Default Probability", "Actual Default Rate")

st.divider()

# ── Confusion Matrix ─────────────────────────────
if eval_res:
    st.subheader("Confusion Matrices (validation-chosen threshold)")
    cols = st.columns(min(4, len(eval_res)))
    for col, res in zip(cols, eval_res):
        cm = np.array(res["confusion_matrix"])
        cm_pct = cm / cm.sum() * 100
        labels = [["TN","FP"],["FN","TP"]]
        text = [[f"{labels[i][j]}<br>{cm[i,j]:,}<br>({cm_pct[i,j]:.1f}%)"
                 for j in range(2)] for i in range(2)]
        fig_cm = go.Figure(go.Heatmap(
            z=cm.tolist(), text=text,
            texttemplate="%{text}",
            colorscale="Blues", showscale=False,
            xgap=3, ygap=3,
        ))
        fig_cm.update_layout(
            title=dict(text=res["model"], font=dict(size=12, color="#e6edf3")),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e6edf3",
            xaxis=dict(tickvals=[0,1], ticktext=["Pred 0","Pred 1"]),
            yaxis=dict(tickvals=[0,1], ticktext=["Actual 0","Actual 1"]),
            height=260, margin=dict(t=40,b=10,l=10,r=10),
        )
        col.plotly_chart(fig_cm, width="stretch")

    st.divider()

# ── SHAP plots if available ──────────────────────
shap_bar = os.path.join(FIG_DIR, "shap_bar.png")
shap_sum = os.path.join(FIG_DIR, "shap_summary.png")
if os.path.exists(shap_bar) or os.path.exists(shap_sum):
    st.subheader("SHAP Feature Importance (Global)")
    c1, c2 = st.columns(2)
    if os.path.exists(shap_bar):
        c1.image(shap_bar, caption="SHAP Bar — Mean |SHAP| Value", width="stretch")
    if os.path.exists(shap_sum):
        c2.image(shap_sum, caption="SHAP Beeswarm — Feature Impact Distribution", width="stretch")
else:
    st.info("Run `python run_pipeline.py` to generate the SHAP plots.")
