"""
dashboard/pages/2_Risk_Segmentation.py
========================================
Page 2 — Risk Segmentation
Deep-dive into Low / Medium / High risk segments with EL breakdown.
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
DATA_PATH  = os.path.join(BASE_DIR, "data", "loan_features.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "loan_clean.csv")
EXCLUDE    = ["default","fico_band","dti_band","income_band","loan_status"]

SEG_COLORS = {"Low": "#4CAF50", "Medium": "#FF9800", "High": "#E53935"}


@st.cache_resource
def load_model():
    p = os.path.join(MODELS_DIR, "best_model.joblib")
    return joblib.load(p) if os.path.exists(p) else None

@st.cache_resource
def load_feature_names():
    p = os.path.join(MODELS_DIR, "feature_names.json")
    if os.path.exists(p):
        with open(p) as f: return json.load(f)
    return []

@st.cache_data(ttl=3600)
def load_data(n=100_000):
    path = DATA_PATH if os.path.exists(DATA_PATH) else CLEAN_PATH
    if not os.path.exists(path): return None
    return pd.read_csv(path, low_memory=False, nrows=n)


def add_preds(model, fn, df):
    if model is None or not fn:
        df["pd_prob"] = np.random.uniform(0.05, 0.45, len(df))
    else:
        obj = df.select_dtypes(include=["object","category"]).columns.tolist()
        drop = [c for c in EXCLUDE + obj if c in df.columns]
        X = pd.DataFrame(0.0, index=df.index, columns=fn)
        common = [c for c in fn if c in df.columns and c not in drop]
        X[common] = df[common].values
        X = X.fillna(0.0)
        df["pd_prob"] = model.predict_proba(X)[:, 1]
    df["risk_segment"] = pd.cut(df["pd_prob"],[-np.inf,0.15,0.35,np.inf],
                                 labels=["Low","Medium","High"])
    ead_col = "loan_amnt" if "loan_amnt" in df.columns else "funded_amnt"
    df["ead"] = df.get(ead_col, pd.Series(10_000, index=df.index))
    df["expected_loss"] = df["pd_prob"] * 0.90 * df["ead"]
    return df


# ── Page ────────────────────────────────────────
st.markdown("<h1>🎯 Risk Segmentation</h1>", unsafe_allow_html=True)

model = load_model()
fn    = load_feature_names()
raw   = load_data()

if raw is None:
    st.warning("Dataset not found. See `data/README.md`.")
    st.stop()

with st.spinner("Segmenting portfolio …"):
    df = add_preds(model, fn, raw.copy())

# ── LGD Sensitivity Slider ───────────────────────
st.sidebar.markdown("### ⚙️ EL Parameters")
lgd = st.sidebar.slider("Loss Given Default (LGD)", 0.50, 1.00, 0.90, 0.01,
                          help="LendingClub empirical LGD ≈ 0.90 for unsecured loans")
df["expected_loss"] = df["pd_prob"] * lgd * df["ead"]

# ── Segment Cards ────────────────────────────────
col1, col2, col3 = st.columns(3)
for col, seg in zip([col1, col2, col3], ["Low", "Medium", "High"]):
    sub = df[df["risk_segment"] == seg]
    col.metric(
        f"{seg} Risk",
        f"{len(sub):,} loans",
        f"EL: ${sub['expected_loss'].sum()/1e6:.1f}M",
        delta_color="off",
    )

st.divider()

# ── PD violin per segment ────────────────────────
st.subheader("PD Distribution per Segment")
fig_vio = px.violin(
    df, x="risk_segment", y="pd_prob",
    color="risk_segment",
    color_discrete_map=SEG_COLORS,
    box=True, points=False,
    category_orders={"risk_segment":["Low","Medium","High"]},
    labels={"pd_prob":"Probability of Default","risk_segment":"Risk Segment"},
)
fig_vio.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                       font_color="#e6edf3", showlegend=False, height=380,
                       xaxis=dict(gridcolor="#21262d"),
                       yaxis=dict(gridcolor="#21262d"))
st.plotly_chart(fig_vio, use_container_width=True)

# ── Exposure vs EL scatter ────────────────────────
st.subheader("Exposure vs Expected Loss")
sample = df.sample(min(8_000, len(df)), random_state=42)
fig_sc = px.scatter(
    sample, x="ead", y="expected_loss",
    color="risk_segment",
    color_discrete_map=SEG_COLORS,
    opacity=0.45,
    labels={"ead":"Loan Amount (EAD, $)","expected_loss":"Expected Loss ($)","risk_segment":"Segment"},
    category_orders={"risk_segment":["Low","Medium","High"]},
)
fig_sc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_color="#e6edf3",
                      legend=dict(bgcolor="rgba(0,0,0,0)"),
                      xaxis=dict(gridcolor="#21262d"),
                      yaxis=dict(gridcolor="#21262d"), height=380)
st.plotly_chart(fig_sc, use_container_width=True)

# ── Detailed segment table ────────────────────────
st.subheader("Segment Detail Table")
seg_grp = df.groupby("risk_segment", observed=True).agg(
    Loans=("pd_prob","count"),
    Avg_PD=("pd_prob","mean"),
    Median_PD=("pd_prob","median"),
    Total_Exposure=("ead","sum"),
    Avg_Loan=("ead","mean"),
    Total_EL=("expected_loss","sum"),
).reset_index()
seg_grp["EL_Rate"] = seg_grp["Total_EL"] / seg_grp["Total_Exposure"]
seg_grp.columns = [
    "Risk Segment","# Loans","Avg PD","Median PD",
    "Total Exposure ($)","Avg Loan ($)","Total EL ($)","EL Rate",
]
seg_grp = seg_grp.set_index("Risk Segment").reindex(["Low","Medium","High"]).reset_index()

st.dataframe(
    seg_grp.style.format({
        "Avg PD":"{:.2%}", "Median PD":"{:.2%}",
        "Total Exposure ($)":"${:,.0f}", "Avg Loan ($)":"${:,.0f}",
        "Total EL ($)":"${:,.0f}", "EL Rate":"{:.2%}",
    }),
    use_container_width=True, hide_index=True,
)

st.caption(f"LGD = {lgd:.2f} | EAD = loan_amnt | EL = PD × LGD × EAD")
