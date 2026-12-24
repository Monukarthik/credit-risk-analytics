"""
dashboard/pages/5_Loan_Assessment.py
=========================================
Page 5 — Individual Loan Assessment
Live PD prediction + SHAP waterfall + Expected Loss + Decision.
"""

import os
import sys

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dashboard.common import SETUP_HINT, get_model
from src.expected_loss import (
    DEFAULT_LGD, EAD_FACTOR, compute_expected_loss, exposure_at_default, lgd_sensitivity,
)
from src.explainability import build_explainer, compute_shap_values
from src.predict import predict_single

PURPOSES = [
    "debt_consolidation", "credit_card", "home_improvement", "major_purchase", "medical",
    "small_business", "car", "moving", "vacation", "house", "wedding", "renewable_energy",
    "other",
]


EMPLOYMENT = {
    "Less than 1 year": 0, **{f"{y} year{'s' if y > 1 else ''}": y for y in range(1, 10)},
    "10+ years": 10, "Not employed / not stated": float("nan"),
}


@st.cache_resource
def get_explainer():
    return build_explainer(get_model())


def shap_chart(drivers):
    """Horizontal bars, largest effect on top."""
    drivers = drivers.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=drivers.tolist(), y=drivers.index.tolist(), orientation="h",
        marker_color=["#E53935" if v > 0 else "#4CAF50" for v in drivers],
    ))
    fig.add_vline(x=0, line_color="#888", line_width=1)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e6edf3",
        xaxis=dict(title="SHAP value (→ increases default risk)", gridcolor="#21262d"),
        yaxis=dict(gridcolor="#21262d"), height=420, margin=dict(t=10, b=10, l=10, r=10),
    )
    return fig


# ── Page ────────────────────────────────────────
st.markdown("<h1>🔍 Individual Loan Assessment</h1>", unsafe_allow_html=True)
st.markdown(
    '<div class="disclaimer">⚠️ <strong>Research Model</strong> — '
    'This tool is for portfolio analytics and educational purposes only. '
    'It must not be used for actual credit decisions.</div>'
    '<div class="disclaimer" style="margin-top:6px;">📋 <strong>EL Model Scope</strong> — '
    'EL = PD × LGD × EAD is a simplified analytics framework. '
    'LGD and EAD are portfolio averages, not loan-level estimates. '
    'This is <em>not</em> an IFRS 9 Expected Credit Loss implementation.</div>'
    '<div class="disclaimer" style="margin-top:6px;">⚙️ <strong>Risk Thresholds</strong> — '
    'Approve / Review / Reject thresholds (15% / 35%) are illustrative policy boundaries '
    'and are not calibrated to a real lender\'s approval policy. '
    'They are fully configurable for scenario analysis.</div>',
    unsafe_allow_html=True,
)

model = get_model()
if model is None:
    st.warning(SETUP_HINT)
    st.stop()

# ── Input Form ──────────────────────────────────
st.subheader("Borrower & Loan Details")

with st.form("loan_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Borrower Profile**")
        annual_inc  = st.number_input("Annual Income ($)",          5_000, 500_000, 60_000, 1_000)
        fico_low    = st.slider("FICO Score",                       660, 850, 700, 5,
                                help="LendingClub's minimum for almost all loans in the data was 660.")
        emp_choice  = st.selectbox("Employment Length", list(EMPLOYMENT), index=5)
        dti         = st.slider("Debt-to-Income Ratio (%)",         0.0, 60.0, 18.0, 0.5)
        delinq_2yrs = st.number_input("Delinquencies (2 yrs)",      0, 20, 0)
        pub_rec     = st.number_input("Public Records",             0, 10, 0)

    with c2:
        st.markdown("**Loan Details**")
        loan_amnt   = st.number_input("Loan Amount ($)",            1_000, 40_000, 12_000, 500)
        int_rate    = st.slider("Interest Rate (%)",                5.0, 31.0, 13.0, 0.25)
        term        = st.selectbox("Term (months)",                 [36, 60])
        purpose     = st.selectbox("Loan Purpose", PURPOSES)
        home        = st.selectbox("Home Ownership", ["MORTGAGE", "RENT", "OWN"])

    with c3:
        st.markdown("**Credit History**")
        revol_util    = st.slider("Revolving Utilisation (%)",      0.0, 100.0, 45.0, 1.0)
        open_acc      = st.number_input("Open Credit Lines",        0, 50, 10)
        inq_last_6mths = st.number_input("Inquiries (6 months)",   0, 20, 1)
        st.markdown("**EL Parameters**")
        lgd           = st.slider("Loss Given Default (LGD)",       0.50, 1.00, DEFAULT_LGD, 0.01)

    submitted = st.form_submit_button("🚀 Assess Loan", width="stretch")

# ── Results ─────────────────────────────────────
if not submitted:
    st.info("👆 Fill in the details above and click **Assess Loan**. "
            "Credit-file details not on this form are treated as typical, not as zero.")
    st.stop()

result = predict_single(
    model, loan_amnt=loan_amnt, annual_inc=annual_inc, dti=dti, int_rate=int_rate,
    fico=fico_low, term=term, revol_util=revol_util, delinq_2yrs=delinq_2yrs,
    open_acc=open_acc, pub_rec=pub_rec, inq_last_6mths=inq_last_6mths,
    purpose=purpose, home_ownership=home, emp_length=EMPLOYMENT[emp_choice],
)
pd_prob, segment = result["pd_prob"], result["risk_segment"]
ead = exposure_at_default(loan_amnt)
el = compute_expected_loss(pd_prob, loan_amnt, lgd)

st.divider()
st.subheader("Assessment Results")
col_d, col_pd, col_el, col_ead = st.columns(4)
col_d.metric("Decision", result["decision"])
col_pd.metric("Probability of Default", f"{pd_prob:.1%}")
col_el.metric("Expected Loss", f"${el:,.0f}")
col_ead.metric("Exposure at Default", f"${ead:,.0f}")

seg_emoji = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}[segment]
risk_color = {"Low": "#1b5e20", "Medium": "#e65100", "High": "#b71c1c"}[segment]
st.markdown(
    f'<div style="background:{risk_color};border-radius:10px;padding:14px 20px;margin:10px 0;">'
    f'<span style="color:white;font-size:1.1rem;font-weight:700;">'
    f'{seg_emoji} Risk Category: {segment}</span><br>'
    f'<span style="color:#ddd;font-size:0.9rem;">'
    f'EL = {pd_prob:.1%} PD × {lgd:.0%} LGD × ${ead:,.0f} EAD = ${el:,.0f}</span></div>',
    unsafe_allow_html=True,
)

st.divider()
st.subheader("SHAP Risk Drivers")
values = compute_shap_values(get_explainer(), model, result["input_df"]).iloc[0]
top = values.loc[values.abs().sort_values(ascending=False).index[:12]]
st.plotly_chart(shap_chart(top), width="stretch")
st.caption("🔴 Red increases default risk  |  🟢 Green decreases it")

st.divider()
st.subheader("LGD Sensitivity Analysis")
sens = lgd_sensitivity(pd_prob, loan_amnt)
fig_sens = go.Figure(go.Scatter(
    x=(sens["LGD"] * 100).tolist(), y=sens["EL ($)"].tolist(),
    mode="lines+markers", line=dict(color="#1565C0", width=2.5), marker=dict(size=7),
))
fig_sens.add_vline(x=lgd * 100, line_dash="dash", line_color="#FF9800",
                   annotation_text=f"Selected LGD={lgd:.0%}", annotation_font_color="#FF9800")
fig_sens.update_layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e6edf3",
    xaxis=dict(title="Loss Given Default (%)", gridcolor="#21262d", ticksuffix="%"),
    yaxis=dict(title="Expected Loss ($)", gridcolor="#21262d", tickprefix="$"),
    height=320, margin=dict(t=10, b=10),
)
st.plotly_chart(fig_sens, width="stretch")
st.caption(f"PD {pd_prob:.1%} and EAD ${ead:,.0f} ({EAD_FACTOR:.0%} of the loan amount) held fixed")
