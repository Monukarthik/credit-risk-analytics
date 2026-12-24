"""
dashboard/pages/2_Risk_Segmentation.py
========================================
Page 2 — Risk Segmentation
Deep-dive into Low / Medium / High risk segments with EL breakdown.
"""

import os
import sys

import plotly.express as px
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dashboard.common import get_portfolio
from src.expected_loss import (
    DEFAULT_LGD, EAD_FACTOR, SEGMENT_COLORS as SEG_COLORS, compute_expected_loss,
    risk_segmentation_table,
)

# ── Page ────────────────────────────────────────
st.markdown("<h1>🎯 Risk Segmentation</h1>", unsafe_allow_html=True)

df = get_portfolio()

# ── LGD Sensitivity Slider ───────────────────────
st.sidebar.markdown("### ⚙️ EL Parameters")
lgd = st.sidebar.slider("Loss Given Default (LGD)", 0.50, 1.00, DEFAULT_LGD, 0.01,
                        help="Share of the balance owed at default that is never recovered. "
                             "Charged-off loans in this dataset averaged about 0.91.")
df["expected_loss"] = compute_expected_loss(df["pd_prob"], df["loan_amnt"], lgd)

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
    df.sample(min(20_000, len(df)), random_state=42), x="risk_segment", y="pd_prob",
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
st.plotly_chart(fig_vio, width="stretch")

# ── Exposure vs EL scatter ────────────────────────
st.subheader("Loan Amount vs Expected Loss")
sample = df.sample(min(8_000, len(df)), random_state=42)
fig_sc = px.scatter(
    sample, x="loan_amnt", y="expected_loss",
    color="risk_segment",
    color_discrete_map=SEG_COLORS,
    opacity=0.45,
    labels={"loan_amnt":"Loan Amount ($)","expected_loss":"Expected Loss ($)","risk_segment":"Segment"},
    category_orders={"risk_segment":["Low","Medium","High"]},
)
fig_sc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_color="#e6edf3",
                      legend=dict(bgcolor="rgba(0,0,0,0)"),
                      xaxis=dict(gridcolor="#21262d"),
                      yaxis=dict(gridcolor="#21262d"), height=380)
st.plotly_chart(fig_sc, width="stretch")

# ── Detailed segment table ────────────────────────
st.subheader("Segment Detail Table")
st.dataframe(
    risk_segmentation_table(df).style.format({
        "# Loans": "{:,}", "Avg PD": "{:.2%}", "Actual Default Rate": "{:.2%}",
        "Total Lent ($)": "${:,.0f}", "Expected Loss ($)": "${:,.0f}", "EL Rate": "{:.2%}",
    }),
    width="stretch", hide_index=True,
)
st.caption(f"EL = PD × LGD × EAD | LGD = {lgd:.2f} | EAD = {EAD_FACTOR:.0%} of the loan amount")
