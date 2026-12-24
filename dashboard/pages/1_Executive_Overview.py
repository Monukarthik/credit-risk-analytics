"""
dashboard/pages/1_Executive_Overview.py
=======================================
Page 1 — Executive Overview
KPI cards + portfolio EL summary + risk breakdown
"""

import os
import sys

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dashboard.common import get_portfolio
from src.expected_loss import portfolio_summary, risk_segmentation_table

# ── Page ────────────────────────────────────────
st.markdown("<h1>🏦 Credit Risk Analytics Platform</h1>", unsafe_allow_html=True)
st.markdown(
    '<div class="disclaimer">⚠️ <strong>Research Model</strong> — '
    'This platform is built for portfolio analytics and educational purposes only. '
    'It is not a production lending decision system.</div>',
    unsafe_allow_html=True,
)

df = get_portfolio()
kpi = portfolio_summary(df)
total_loans = kpi["total_loans"]
st.caption(f"Portfolio: {total_loans:,} held-out test loans the model never saw in training.")

# ── KPI Cards ───────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Loans",          f"{total_loans:,}")
col2.metric("Total Lent",           f"${kpi['total_lent']/1e9:.2f}B")
col3.metric("Expected Loss",        f"${kpi['total_expected_loss']/1e6:.1f}M")
col4.metric("Avg Predicted PD",     f"{kpi['avg_pd']:.1%}")
col5.metric("Actual Default Rate",  f"{kpi['default_rate']:.1%}")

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
    st.plotly_chart(fig_donut, width="stretch")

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
    st.plotly_chart(fig_bar, width="stretch")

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
st.plotly_chart(fig_hist, width="stretch")

# ── Segment Summary Table ────────────────────────
st.subheader("Portfolio Summary by Risk Segment")
st.dataframe(
    risk_segmentation_table(df).style.format({
        "# Loans": "{:,}", "Avg PD": "{:.2%}", "Actual Default Rate": "{:.2%}",
        "Total Lent ($)": "${:,.0f}", "Expected Loss ($)": "${:,.0f}", "EL Rate": "{:.2%}",
    }),
    width="stretch", hide_index=True,
)
