"""
dashboard/pages/4_Model_Performance.py
=========================================
Page 4 — Model Performance
ROC curve, PR curve, confusion matrix, feature importance.
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import joblib

warnings.filterwarnings("ignore")

DASH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR  = os.path.dirname(DASH_DIR)
sys.path.insert(0, BASE_DIR)

MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
FIG_DIR = os.path.join(REPORTS_DIR, "figures")
DATA_PATH  = os.path.join(BASE_DIR, "data", "loan_features.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "loan_clean.csv")
EXCLUDE    = ["default","fico_band","dti_band","income_band","loan_status"]

MODEL_COLORS = {
    "Logistic Regression": "#1565C0",
    "Decision Tree": "#E65100",
    "Random Forest": "#2E7D32",
    "XGBoost": "#6A1B9A",
}


@st.cache_resource
def load_all_models():
    names = ["logistic_regression","decision_tree","random_forest","xgboost"]
    models = {}
    for n in names:
        p = os.path.join(MODELS_DIR, f"{n}.joblib")
        if os.path.exists(p):
            label = n.replace("_"," ").title()
            models[label] = joblib.load(p)
    return models

@st.cache_resource
def load_feature_names():
    p = os.path.join(MODELS_DIR, "feature_names.json")
    if os.path.exists(p):
        with open(p) as f: return json.load(f)
    return []

@st.cache_data(ttl=3600)
def load_eval_results():
    p = os.path.join(MODELS_DIR, "evaluation_results.json")
    if os.path.exists(p):
        with open(p) as f: return json.load(f)
    return []

@st.cache_data(ttl=3600)
def load_test_data(n=30_000):
    path = DATA_PATH if os.path.exists(DATA_PATH) else CLEAN_PATH
    if not os.path.exists(path): return None, None
    df = pd.read_csv(path, low_memory=False, nrows=n)
    if "default" not in df.columns: return None, None
    obj = df.select_dtypes(include=["object","category"]).columns.tolist()
    drop = [c for c in EXCLUDE + obj if c in df.columns]
    X = df.drop(columns=drop)
    X = X.fillna(0.0)
    y = df["default"]
    mask = X.notna().all(axis=1) & y.notna()
    return X[mask], y[mask]


# ── Page ────────────────────────────────────────
st.markdown("<h1>📈 Model Performance</h1>", unsafe_allow_html=True)
st.markdown(
    "> ⚠️ **Note**: Accuracy is not the primary metric here. "
    "With ~18% default rate, a naive 'predict-all-non-default' model achieves 82% accuracy. "
    "We use **ROC-AUC, PR-AUC, and F1** as the primary metrics.",
    unsafe_allow_html=False,
)

models      = load_all_models()
fn          = load_feature_names()
eval_res    = load_eval_results()

X_test, y_test = load_test_data()

# ── Metrics Table from saved results ────────────
if eval_res:
    st.subheader("Model Comparison — Key Metrics")
    res_df = pd.DataFrame(eval_res)[[
        "model","roc_auc","pr_auc","f1_opt","precision","recall","brier","opt_threshold"
    ]].sort_values("roc_auc", ascending=False).reset_index(drop=True)
    res_df.columns = [
        "Model","ROC-AUC","PR-AUC","F1 (opt)","Precision","Recall","Brier","Opt Threshold"
    ]
    # Highlight best in each column
    st.dataframe(
        res_df.style.highlight_max(
            subset=["ROC-AUC","PR-AUC","F1 (opt)","Precision","Recall"],
            color="#1b5e20", axis=0,
        ).highlight_min(
            subset=["Brier","Opt Threshold"], color="#1b5e20", axis=0,
        ).format({
            "ROC-AUC":"{:.4f}","PR-AUC":"{:.4f}","F1 (opt)":"{:.4f}",
            "Precision":"{:.4f}","Recall":"{:.4f}","Brier":"{:.4f}",
            "Opt Threshold":"{:.2f}",
        }),
        use_container_width=True, hide_index=True,
    )
    st.divider()

# ── ROC + PR Curves ──────────────────────────────
if models and X_test is not None and fn:
    from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score, roc_auc_score

    tab_roc, tab_pr = st.tabs(["ROC Curve", "Precision-Recall Curve"])

    # Align test data
    X_aligned = pd.DataFrame(0.0, index=X_test.index, columns=fn)
    common = [c for c in fn if c in X_test.columns]
    X_aligned[common] = X_test[common].values

    with tab_roc:
        fig_roc = go.Figure()
        for name, model in models.items():
            try:
                y_prob = model.predict_proba(X_aligned)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_prob)
                auc = roc_auc_score(y_test, y_prob)
                color = MODEL_COLORS.get(name, "#888")
                fig_roc.add_trace(go.Scatter(
                    x=fpr.tolist(), y=tpr.tolist(),
                    mode="lines", name=f"{name} (AUC={auc:.3f})",
                    line=dict(color=color, width=2.5),
                ))
            except Exception: pass

        fig_roc.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",
                                      name="Random (AUC=0.500)",
                                      line=dict(color="#555",dash="dash",width=1)))
        fig_roc.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e6edf3", height=480,
            xaxis=dict(title="False Positive Rate",gridcolor="#21262d"),
            yaxis=dict(title="True Positive Rate",gridcolor="#21262d"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with tab_pr:
        fig_pr = go.Figure()
        baseline = float(y_test.mean())
        for name, model in models.items():
            try:
                y_prob = model.predict_proba(X_aligned)[:, 1]
                prec, rec, _ = precision_recall_curve(y_test, y_prob)
                pr_auc = average_precision_score(y_test, y_prob)
                color = MODEL_COLORS.get(name, "#888")
                fig_pr.add_trace(go.Scatter(
                    x=rec.tolist(), y=prec.tolist(),
                    mode="lines", name=f"{name} (PR-AUC={pr_auc:.3f})",
                    line=dict(color=color, width=2.5),
                ))
            except Exception: pass

        fig_pr.add_hline(y=baseline, line_dash="dash", line_color="#555",
                          annotation_text=f"Baseline ({baseline:.3f})",
                          annotation_font_color="#888")
        fig_pr.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e6edf3", height=480,
            xaxis=dict(title="Recall",gridcolor="#21262d"),
            yaxis=dict(title="Precision",gridcolor="#21262d"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    st.divider()

# ── Confusion Matrix ─────────────────────────────
if eval_res:
    st.subheader("Confusion Matrices (Optimal Threshold)")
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
        col.plotly_chart(fig_cm, use_container_width=True)

    st.divider()

# ── Feature Importance (XGBoost) ─────────────────
st.subheader("Feature Importance — XGBoost")
xgb_model = models.get("Xgboost") or models.get("XGBoost")
if xgb_model and fn:
    try:
        clf = xgb_model if not hasattr(xgb_model, "named_steps") else xgb_model.named_steps["clf"]
        importance = clf.feature_importances_
        fi_df = pd.DataFrame({"Feature": fn, "Importance": importance})
        fi_df = fi_df.sort_values("Importance", ascending=False).head(20)

        fig_fi = go.Figure(go.Bar(
            y=fi_df["Feature"].tolist()[::-1],
            x=fi_df["Importance"].tolist()[::-1],
            orientation="h",
            marker_color="#6A1B9A",
        ))
        fig_fi.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e6edf3",
            xaxis=dict(title="Feature Importance (gain)", gridcolor="#21262d"),
            yaxis=dict(gridcolor="#21262d"),
            height=550, margin=dict(t=10,b=10),
        )
        st.plotly_chart(fig_fi, use_container_width=True)
    except Exception as e:
        st.info(f"Feature importance chart unavailable: {e}")

# ── SHAP plots if available ──────────────────────
shap_bar = os.path.join(FIG_DIR, "shap_bar.png")
shap_sum = os.path.join(FIG_DIR, "shap_summary.png")
if os.path.exists(shap_bar) or os.path.exists(shap_sum):
    st.subheader("SHAP Feature Importance (Global)")
    c1, c2 = st.columns(2)
    if os.path.exists(shap_bar):
        c1.image(shap_bar, caption="SHAP Bar — Mean |SHAP| Value", use_container_width=True)
    if os.path.exists(shap_sum):
        c2.image(shap_sum, caption="SHAP Beeswarm — Feature Impact Distribution", use_container_width=True)
else:
    st.info("Run `python src/explainability.py` to generate SHAP plots.")
