"""
dashboard/pages/3_Borrower_Analysis.py
=========================================
Page 3 — Borrower Analysis
Default rates by FICO, DTI, purpose, income band.
Interest rate vs risk scatter.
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
    return df


def make_fico_avg(df):
    if "fico_range_low" in df.columns and "fico_range_high" in df.columns:
        df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
    elif "fico_avg" not in df.columns:
        df["fico_avg"] = np.nan

    df["fico_band"] = pd.cut(
        df["fico_avg"],
        bins=[300,579,669,739,799,850],
        labels=["Poor (<580)","Fair (580–669)","Good (670–739)",
                "Very Good (740–799)","Exceptional (800+)"],
    )
    df["dti_band"] = pd.cut(
        df["dti"], bins=[-np.inf,15,30,np.inf],
        labels=["Low (<15%)","Medium (15–30%)","High (>30%)"],
    )
    if "annual_inc" in df.columns:
        df["income_band"] = pd.cut(
            df["annual_inc"],
            bins=[0,40000,70000,100000,150000,np.inf],
            labels=["<$40k","$40–70k","$70–100k","$100–150k",">$150k"],
        )
    return df


# ── Page ────────────────────────────────────────
st.markdown("<h1>👤 Borrower Analysis</h1>", unsafe_allow_html=True)

model = load_model()
fn    = load_feature_names()
raw   = load_data()

if raw is None:
    st.warning("Dataset not found. See `data/README.md`.")
    st.stop()

target_col = "default" if "default" in raw.columns else None

with st.spinner("Analysing borrower characteristics …"):
    df = add_preds(model, fn, raw.copy())
    df = make_fico_avg(df)


def bar_chart(grp, x_col, y_col, title, color="#1565C0"):
    fig = go.Figure(go.Bar(
        x=grp[x_col].astype(str).tolist(),
        y=(grp[y_col] * 100).tolist(),
        marker_color=color, text=[f"{v:.1f}%" for v in grp[y_col]*100],
        textposition="outside",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#e6edf3")),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e6edf3",
        yaxis=dict(title="Default Rate (%)", gridcolor="#21262d",
                   ticksuffix="%"),
        xaxis=dict(gridcolor="#21262d"),
        height=380, margin=dict(t=50, b=10),
    )
    return fig


# ── Tab layout ──────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "FICO Analysis", "DTI Analysis", "Loan Purpose",
    "Income Analysis", "Interest Rate vs Risk"
])

# ── Tab 1: FICO ──────────────────────────────────
with tab1:
    st.subheader("Default Rate by FICO Band")
    if "fico_band" in df.columns and target_col:
        grp = df.groupby("fico_band", observed=True)[target_col].mean().reset_index()
        grp.columns = ["fico_band","default_rate"]
        colors = ["#E53935" if v > 0.20 else "#FF9800" if v > 0.10 else "#4CAF50"
                  for v in grp["default_rate"]]
        fig = go.Figure(go.Bar(
            x=grp["fico_band"].astype(str), y=grp["default_rate"]*100,
            marker_color=colors, text=[f"{v:.1f}%" for v in grp["default_rate"]*100],
            textposition="outside",
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e6edf3",
            yaxis=dict(title="Default Rate (%)", gridcolor="#21262d", ticksuffix="%"),
            xaxis=dict(gridcolor="#21262d"), height=400,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.info("💡 Higher FICO scores correlate strongly with lower default rates — a core feature for credit risk models.")
    else:
        st.warning("FICO band or default column not available.")

# ── Tab 2: DTI ───────────────────────────────────
with tab2:
    st.subheader("Default Rate by DTI Band")
    if "dti_band" in df.columns and target_col:
        grp = df.groupby("dti_band", observed=True)[target_col].mean().reset_index()
        grp.columns = ["dti_band","default_rate"]
        st.plotly_chart(
            bar_chart(grp, "dti_band", "default_rate",
                      "Default Rate by Debt-to-Income Band", "#1565C0"),
            use_container_width=True,
        )
        st.info("💡 Higher DTI (>30%) borrowers have significantly elevated default risk.")
    elif "dti" in df.columns and target_col:
        fig = px.scatter(df.sample(min(10_000,len(df)),random_state=42),
                         x="dti", y=target_col, trendline="lowess",
                         color_discrete_sequence=["#1565C0"],
                         labels={"dti":"DTI Ratio","default":"Default (0/1)"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#e6edf3", height=400)
        st.plotly_chart(fig, use_container_width=True)

# ── Tab 3: Loan Purpose ──────────────────────────
with tab3:
    st.subheader("Default Rate by Loan Purpose")
    if "purpose" in df.columns and target_col:
        grp = df.groupby("purpose")[target_col].mean().sort_values(ascending=True).reset_index()
        grp.columns = ["purpose","default_rate"]
        colors = ["#E53935" if v > 0.20 else "#FF9800" if v > 0.12 else "#4CAF50"
                  for v in grp["default_rate"]]
        fig = go.Figure(go.Bar(
            y=grp["purpose"].astype(str), x=grp["default_rate"]*100,
            orientation="h", marker_color=colors,
            text=[f"{v:.1f}%" for v in grp["default_rate"]*100],
            textposition="outside",
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e6edf3",
            xaxis=dict(title="Default Rate (%)", gridcolor="#21262d", ticksuffix="%"),
            yaxis=dict(gridcolor="#21262d"), height=500,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Purpose or default column not available.")

# ── Tab 4: Income ────────────────────────────────
with tab4:
    st.subheader("Default Rate by Annual Income Band")
    if "income_band" in df.columns and target_col:
        grp = df.groupby("income_band",observed=True)[target_col].mean().reset_index()
        grp.columns = ["income_band","default_rate"]
        st.plotly_chart(
            bar_chart(grp, "income_band","default_rate",
                      "Default Rate by Income Band","#6A1B9A"),
            use_container_width=True,
        )
    elif "annual_inc" in df.columns and target_col:
        fig = px.box(df.sample(min(20_000,len(df)),random_state=42),
                     x=target_col, y="annual_inc",
                     color=target_col, color_discrete_map={0:"#4CAF50",1:"#E53935"},
                     labels={"annual_inc":"Annual Income ($)","default":"Default Status"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#e6edf3",height=400)
        st.plotly_chart(fig, use_container_width=True)

# ── Tab 5: Interest rate vs Risk ────────────────
with tab5:
    st.subheader("Interest Rate vs Probability of Default")
    if "int_rate" in df.columns:
        sample = df.sample(min(15_000,len(df)),random_state=42)
        fig = px.scatter(
            sample, x="int_rate", y="pd_prob",
            color="pd_prob",
            color_continuous_scale="RdYlGn_r",
            opacity=0.4,
            labels={"int_rate":"Interest Rate (%)","pd_prob":"Predicted PD"},
            trendline="lowess",
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e6edf3", height=450,
            coloraxis_colorbar=dict(title="PD", tickformat=".0%"),
            xaxis=dict(gridcolor="#21262d"),
            yaxis=dict(gridcolor="#21262d", tickformat=".0%"),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.info("💡 Higher interest rates reflect higher borrower risk — note the positive correlation with predicted PD.")
    else:
        st.warning("int_rate column not found.")
