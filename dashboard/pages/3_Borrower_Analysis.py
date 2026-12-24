"""
dashboard/pages/3_Borrower_Analysis.py
=========================================
Page 3 — Borrower Analysis
Default rates by FICO, DTI, purpose, income band.
Interest rate vs risk scatter.
"""

import os
import sys

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dashboard.common import get_portfolio
from src.feature_engineering import add_bands

# ── Page ────────────────────────────────────────
st.markdown("<h1>👤 Borrower Analysis</h1>", unsafe_allow_html=True)

df = add_bands(get_portfolio())
target_col = "default"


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
        st.plotly_chart(fig, width="stretch")
        st.info("Default rate falls as FICO rises.")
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
            width="stretch",
        )
        st.info("Actual default rate in each debt-to-income band.")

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
        st.plotly_chart(fig, width="stretch")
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
            width="stretch",
        )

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
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e6edf3", height=450,
            coloraxis_colorbar=dict(title="PD", tickformat=".0%"),
            xaxis=dict(gridcolor="#21262d"),
            yaxis=dict(gridcolor="#21262d", tickformat=".0%"),
        )
        st.plotly_chart(fig, width="stretch")
        st.info("LendingClub set higher rates for borrowers it judged riskier, so the rate carries its own risk assessment.")
    else:
        st.warning("int_rate column not found.")
