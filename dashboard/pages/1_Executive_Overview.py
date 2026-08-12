"""
dashboard/pages/1_Executive_Overview.py
=======================================
Page 1 — Executive Overview
KPI cards + portfolio EL summary + risk breakdown
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import joblib

warnings.filterwarnings("ignore")

# ── Path setup ──────────────────────────────────
DASH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR  = os.path.dirname(DASH_DIR)
sys.path.insert(0, BASE_DIR)

MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH  = os.path.join(BASE_DIR, "data", "loan_features.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "loan_clean.csv")
EXCLUDE    = ["default", "fico_band", "dti_band", "income_band", "loan_status"]


# ── Cached loaders ──────────────────────────────
@st.cache_resource
def load_model():
    p = os.path.join(MODELS_DIR, "best_model.joblib")
    return joblib.load(p) if os.path.exists(p) else None

@st.cache_resource
def load_feature_names():
    p = os.path.join(MODELS_DIR, "feature_names.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return []

@st.cache_data(ttl=3600)
def load_portfolio(n: int = 100_000):
    path = DATA_PATH if os.path.exists(DATA_PATH) else CLEAN_PATH
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, low_memory=False, nrows=n)
    return df


def add_predictions(model, feature_names, df):
    if model is None or not feature_names:
        df["pd_prob"] = np.random.uniform(0.05, 0.45, len(df))
    else:
        obj = df.select_dtypes(include=["object","category"]).columns.tolist()
        drop = [c for c in EXCLUDE + obj if c in df.columns]
        X = pd.DataFrame(0.0, index=df.index, columns=feature_names)
        common = [c for c in feature_names if c in df.columns and c not in drop]
        X[common] = df[common].values
        X = X.fillna(0.0)
        df["pd_prob"] = model.predict_proba(X)[:, 1]

    df["risk_segment"] = pd.cut(
        df["pd_prob"], bins=[-np.inf, 0.15, 0.35, np.inf],
        labels=["Low", "Medium", "High"]
    )
    lgd = 0.90
    ead_col = "loan_amnt" if "loan_amnt" in df.columns else "funded_amnt"
    df["ead"] = df.get(ead_col, pd.Series(10_000, index=df.index))
    df["expected_loss"] = df["pd_prob"] * lgd * df["ead"]
    return df


# ── Page ────────────────────────────────────────
st.markdown("<h1>🏦 Credit Risk Analytics Platform</h1>", unsafe_allow_html=True)
st.markdown(
    '<div class="disclaimer">⚠️ <strong>Research Model</strong> — '
    'This platform is built for portfolio analytics and educational purposes only. '
    'It is not a production lending decision system.</div>',
    unsafe_allow_html=True,
)

model        = load_model()
feature_names = load_feature_names()
df_raw       = load_portfolio()

if df_raw is None:
    st.warning(
        "📂 Dataset not found. Please download `loan.csv` and place it in the `data/` folder.\n\n"
        "See `data/README.md` for instructions."
    )
    st.stop()

with st.spinner("Computing portfolio metrics …"):
    df = add_predictions(model, feature_names, df_raw.copy())

# ── KPI Cards ───────────────────────────────────
total_loans    = len(df)
total_exposure = df["ead"].sum()
total_el       = df["expected_loss"].sum()
avg_pd         = df["pd_prob"].mean()
default_col    = "default" if "default" in df.columns else None
actual_dr      = df[default_col].mean() if default_col else None
avg_loan       = df["ead"].mean()

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Loans",       f"{total_loans:,}")
col2.metric("Total Exposure",    f"${total_exposure/1e9:.2f}B")
col3.metric("Portfolio EL",      f"${total_el/1e6:.1f}M")
col4.metric("Avg Probability of Default", f"{avg_pd:.1%}")
col5.metric("Avg Loan Size",     f"${avg_loan:,.0f}")

st.divider()

# ── Charts Row ──────────────────────────────────
c1, c2 = st.columns([1, 1])

with c1:
    st.subheader("Risk Segment Distribution")
    seg_counts = df["risk_segment"].value_counts().reindex(["Low","Medium","High"])
    fig_donut = go.Figure(go.Pie(
        labels=seg_counts.index.tolist(),
        values=seg_counts.values.tolist(),
        hole=0.55,
        marker_colors=["#4CAF50","#FF9800","#E53935"],
        textinfo="label+percent",
        textfont_size=13,
    ))
    fig_donut.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e6edf3",
        showlegend=False,
        margin=dict(t=20, b=20, l=20, r=20),
        height=320,
        annotations=[dict(text=f"{total_loans:,}<br>Loans",
                          x=0.5, y=0.5, font_size=15, showarrow=False,
                          font_color="#e6edf3")],
    )
    st.plotly_chart(fig_donut, use_container_width=True)

with c2:
    st.subheader("Expected Loss by Risk Segment")
    seg_el = df.groupby("risk_segment", observed=True)["expected_loss"].sum().reindex(["Low","Medium","High"])
    fig_bar = go.Figure(go.Bar(
        x=seg_el.index.tolist(),
        y=(seg_el.values / 1e6).tolist(),
        marker_color=["#4CAF50","#FF9800","#E53935"],
        text=[f"${v:.1f}M" for v in seg_el.values/1e6],
        textposition="outside",
        textfont_size=13,
    ))
    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e6edf3",
        yaxis_title="Expected Loss ($ Millions)",
        xaxis_title="Risk Segment",
        margin=dict(t=20, b=20, l=20, r=20),
        height=320,
        xaxis=dict(gridcolor="#21262d"),
        yaxis=dict(gridcolor="#21262d"),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# ── PD Distribution ─────────────────────────────
st.subheader("Portfolio PD Distribution")
fig_hist = px.histogram(
    df, x="pd_prob", nbins=60,
    color="risk_segment",
    color_discrete_map={"Low":"#4CAF50","Medium":"#FF9800","High":"#E53935"},
    labels={"pd_prob": "Probability of Default", "risk_segment": "Risk Segment"},
    opacity=0.85,
)
fig_hist.add_vline(x=0.15, line_dash="dash", line_color="#4CAF50",
                   annotation_text="Low/Med (0.15)", annotation_font_color="#4CAF50")
fig_hist.add_vline(x=0.35, line_dash="dash", line_color="#E53935",
                   annotation_text="Med/High (0.35)", annotation_font_color="#E53935")
fig_hist.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font_color="#e6edf3",
    legend_bgcolor="rgba(0,0,0,0)",
    height=350,
    margin=dict(t=10, b=10),
    xaxis=dict(gridcolor="#21262d"),
    yaxis=dict(gridcolor="#21262d", title="Count"),
)
st.plotly_chart(fig_hist, use_container_width=True)

# ── Segment Summary Table ────────────────────────
st.subheader("Portfolio Summary by Risk Segment")
seg_table = df.groupby("risk_segment", observed=True).agg(
    Loans=("pd_prob", "count"),
    Avg_PD=("pd_prob", "mean"),
    Total_Exposure=("ead", "sum"),
    Total_EL=("expected_loss", "sum"),
).reset_index()
seg_table["EL_Rate"] = seg_table["Total_EL"] / seg_table["Total_Exposure"]
seg_table.columns = ["Risk Segment","# Loans","Avg PD","Total Exposure ($)","Expected Loss ($)","EL Rate"]
seg_table = seg_table.set_index("Risk Segment").reindex(["Low","Medium","High"]).reset_index()

st.dataframe(
    seg_table.style.format({
        "Avg PD": "{:.2%}",
        "Total Exposure ($)": "${:,.0f}",
        "Expected Loss ($)": "${:,.0f}",
        "EL Rate": "{:.2%}",
    }),
    use_container_width=True,
    hide_index=True,
)
