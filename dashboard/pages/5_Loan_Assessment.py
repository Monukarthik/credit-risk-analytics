"""
dashboard/pages/5_Loan_Assessment.py
=========================================
Page 5 — Individual Loan Assessment
Live PD prediction + SHAP waterfall + Expected Loss + Decision.
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import joblib
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

warnings.filterwarnings("ignore")

DASH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR  = os.path.dirname(DASH_DIR)
sys.path.insert(0, BASE_DIR)

MODELS_DIR = os.path.join(BASE_DIR, "models")

PD_LOW  = 0.15
PD_HIGH = 0.35
DEFAULT_LGD = 0.90

# Label-encoding map for 'purpose' — must match the LabelEncoder ordering
# produced during preprocessing (alphabetical fit on training strings).
# Verified against data_preprocessing.py encode_categoricals().
PURPOSE_MAP = {
    "car": 0, "credit_card": 1, "debt_consolidation": 2,
    "educational": 3, "home_improvement": 4, "house": 5,
    "major_purchase": 6, "medical": 7, "moving": 8, "other": 9,
    "renewable_energy": 10, "small_business": 11,
    "vacation": 12, "wedding": 13,
}


@st.cache_resource
def load_model_and_explainer():
    """Load model and build SHAP explainer (cached across sessions)."""
    mp = os.path.join(MODELS_DIR, "best_model.joblib")
    fp = os.path.join(MODELS_DIR, "feature_names.json")
    if not os.path.exists(mp):
        return None, None, []
    model = joblib.load(mp)
    with open(fp) as f:
        fn = json.load(f)
    try:
        import shap
        clf = model if not hasattr(model,"named_steps") else model.named_steps.get("clf", model)
        explainer = shap.TreeExplainer(clf)
    except Exception:
        explainer = None
    return model, explainer, fn


def predict_and_explain(model, explainer, fn, inputs: dict) -> dict:
    """Run prediction + SHAP for one loan."""
    row = dict.fromkeys(fn, 0.0)
    row.update({k: v for k, v in inputs.items() if k in row})
    input_df = pd.DataFrame([row])[fn]

    pd_prob = float(model.predict_proba(input_df)[0, 1])
    lgd = inputs.get("lgd", DEFAULT_LGD)
    ead = inputs.get("loan_amnt", 10_000)
    el  = pd_prob * lgd * ead

    if pd_prob < PD_LOW:
        seg, decision, badge_cls = "Low", "✅ Approve", "badge-low"
    elif pd_prob < PD_HIGH:
        seg, decision, badge_cls = "Medium", "🔍 Review", "badge-medium"
    else:
        seg, decision, badge_cls = "High", "❌ Reject", "badge-high"

    # SHAP
    shap_fig = None
    top_drivers = []
    if explainer is not None:
        try:
            import shap
            exp = explainer(input_df)
            sv = exp.values[0]
            if sv.ndim > 1: sv = sv[:, 1]
            top_idx = np.argsort(np.abs(sv))[::-1][:12]
            top_drivers = [(fn[i], float(sv[i])) for i in top_idx]

            # Waterfall chart via Plotly
            feats  = [d[0] for d in top_drivers]
            values = [d[1] for d in top_drivers]
            colors = ["#E53935" if v > 0 else "#4CAF50" for v in values]

            shap_fig = go.Figure(go.Bar(
                x=values[::-1], y=feats[::-1],
                orientation="h",
                marker_color=colors[::-1],
            ))
            shap_fig.add_vline(x=0, line_color="#888", line_width=1)
            shap_fig.update_layout(
                title="SHAP Waterfall — Risk Drivers",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e6edf3",
                xaxis=dict(title="SHAP Value (→ increases default risk)",
                           gridcolor="#21262d"),
                yaxis=dict(gridcolor="#21262d"),
                height=420, margin=dict(t=40,b=10,l=10,r=10),
            )
        except Exception as e:
            shap_fig = None

    return {
        "pd_prob": pd_prob,
        "el": el,
        "lgd": lgd,
        "ead": ead,
        "risk_segment": seg,
        "decision": decision,
        "badge_cls": badge_cls,
        "shap_fig": shap_fig,
        "top_drivers": top_drivers,
    }


# ── Page ────────────────────────────────────────
st.markdown("<h1>🔍 Individual Loan Assessment</h1>", unsafe_allow_html=True)
st.markdown(
    '<div class="disclaimer">⚠️ <strong>Research Model</strong> — '
    'This tool is for portfolio analytics and educational purposes only. '
    'It must not be used for actual credit decisions.</div>'
    '<div class="disclaimer" style="margin-top:6px;">📋 <strong>EL Model Scope</strong> — '
    'EL = PD × LGD × EAD is a simplified analytics framework. '
    'LGD is a configurable assumption (not empirically derived per loan). '
    'This is <em>not</em> an IFRS 9 Expected Credit Loss implementation.</div>'
    '<div class="disclaimer" style="margin-top:6px;">⚙️ <strong>Risk Thresholds</strong> — '
    'Approve / Review / Reject thresholds (15% / 35%) are illustrative policy boundaries '
    'and are not calibrated to a real lender\'s approval policy. '
    'They are fully configurable for scenario analysis.</div>',
    unsafe_allow_html=True,
)

model, explainer, fn = load_model_and_explainer()
model_loaded = model is not None

if not model_loaded:
    st.warning(
        "📂 Model not found. Run `python src/train.py` first, "
        "then place the dataset in `data/loan.csv`."
    )

# ── Input Form ──────────────────────────────────
st.subheader("Borrower & Loan Details")

with st.form("loan_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Borrower Profile**")
        annual_inc  = st.number_input("Annual Income ($)",          5_000, 500_000, 60_000, 1_000)
        fico_low    = st.slider("FICO Score",                       580, 850, 720, 5)
        dti         = st.slider("Debt-to-Income Ratio (%)",         0.0, 60.0, 18.0, 0.5)
        delinq_2yrs = st.number_input("Delinquencies (2 yrs)",      0, 20, 0)
        pub_rec     = st.number_input("Public Records",             0, 10, 0)

    with c2:
        st.markdown("**Loan Details**")
        loan_amnt   = st.number_input("Loan Amount ($)",            1_000, 40_000, 12_000, 500)
        int_rate    = st.slider("Interest Rate (%)",                5.0, 30.0, 12.0, 0.25)
        term        = st.selectbox("Term (months)",                 [36, 60])
        purpose_val = st.selectbox("Loan Purpose",
                                   ["debt_consolidation","credit_card","home_improvement",
                                    "major_purchase","medical","small_business","other"])

    with c3:
        st.markdown("**Credit History**")
        revol_util    = st.slider("Revolving Utilisation (%)",      0.0, 100.0, 45.0, 1.0)
        open_acc      = st.number_input("Open Credit Lines",        0, 50, 10)
        inq_last_6mths = st.number_input("Inquiries (6 months)",   0, 20, 1)
        st.markdown("**EL Parameters**")
        lgd           = st.slider("Loss Given Default (LGD)",       0.50, 1.00, 0.90, 0.01)

    submitted = st.form_submit_button("🚀 Assess Loan", use_container_width=True)

# ── Results ─────────────────────────────────────
if submitted:
    if not model_loaded:
        st.error("Cannot assess — model not loaded.")
    else:
        inputs = {
            "loan_amnt": loan_amnt, "funded_amnt": loan_amnt,
            "annual_inc": annual_inc, "dti": dti,
            "int_rate": int_rate, "fico_range_low": fico_low,
            "fico_avg": fico_low + 5, "term": term,
            "revol_util": revol_util, "delinq_2yrs": delinq_2yrs,
            "open_acc": open_acc, "pub_rec": pub_rec,
            "inq_last_6mths": inq_last_6mths,
            # Purpose encoded to match training LabelEncoder (alphabetical)
            "purpose": PURPOSE_MAP.get(purpose_val, 9),  # 9 = 'other' fallback
            "loan_to_income": loan_amnt / max(annual_inc, 1),
            "installment": (loan_amnt*(int_rate/1200))/(1-(1+int_rate/1200)**-term)
                            if int_rate > 0 else loan_amnt/term,
            "lgd": lgd,
        }

        with st.spinner("Running model …"):
            result = predict_and_explain(model, explainer, fn, inputs)

        st.divider()
        st.subheader("Assessment Results")

        # Decision badge
        seg_emoji = {"Low":"🟢","Medium":"🟡","High":"🔴"}[result["risk_segment"]]
        col_d, col_pd, col_el, col_lgd = st.columns(4)
        col_d.metric( "Decision",            result["decision"])
        col_pd.metric("Probability of Default", f"{result['pd_prob']:.1%}")
        col_el.metric("Expected Loss",       f"${result['el']:,.0f}")
        col_lgd.metric("EAD",               f"${result['ead']:,}")

        # Risk segment callout
        risk_color = {"Low":"#1b5e20","Medium":"#e65100","High":"#b71c1c"}[result["risk_segment"]]
        st.markdown(
            f'<div style="background:{risk_color};border-radius:10px;padding:14px 20px;'
            f'margin:10px 0;">'
            f'<span style="color:white;font-size:1.1rem;font-weight:700;">'
            f'{seg_emoji} Risk Category: {result["risk_segment"]}</span><br>'
            f'<span style="color:#ddd;font-size:0.9rem;">'
            f'EL = {result["pd_prob"]:.1%} PD × {result["lgd"]:.0%} LGD × ${result["ead"]:,} EAD'
            f' = ${result["el"]:,.0f}</span></div>',
            unsafe_allow_html=True,
        )

        st.divider()

        # SHAP waterfall
        if result["shap_fig"] is not None:
            st.subheader("SHAP Risk Drivers")
            st.plotly_chart(result["shap_fig"], use_container_width=True)
            st.caption(
                "🔴 Red bars increase default risk  |  🟢 Green bars decrease default risk  |  "
                "Values are SHAP contributions in log-odds space."
            )

            # Top driver narrative
            if result["top_drivers"]:
                st.subheader("Key Risk Factors")
                pos_drivers = [(f,v) for f,v in result["top_drivers"] if v > 0][:4]
                neg_drivers = [(f,v) for f,v in result["top_drivers"] if v < 0][:4]
                col_r, col_p = st.columns(2)
                with col_r:
                    st.markdown("**🔴 Risk-Increasing Factors**")
                    for feat, val in pos_drivers:
                        st.markdown(f"- `{feat}`: +{val:.4f}")
                with col_p:
                    st.markdown("**🟢 Risk-Decreasing Factors**")
                    for feat, val in neg_drivers:
                        st.markdown(f"- `{feat}`: {val:.4f}")
        else:
            st.info("Install SHAP (`pip install shap`) and run `src/explainability.py` to see risk drivers.")

        # LGD sensitivity
        st.divider()
        st.subheader("LGD Sensitivity Analysis")
        lgd_vals = np.linspace(0.50, 1.00, 11)
        el_vals  = result["pd_prob"] * lgd_vals * loan_amnt
        fig_sens = go.Figure(go.Scatter(
            x=(lgd_vals*100).tolist(), y=el_vals.tolist(),
            mode="lines+markers", line=dict(color="#1565C0", width=2.5),
            marker=dict(size=7),
        ))
        fig_sens.add_vline(x=lgd*100, line_dash="dash", line_color="#FF9800",
                           annotation_text=f"Selected LGD={lgd:.0%}",
                           annotation_font_color="#FF9800")
        fig_sens.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e6edf3",
            xaxis=dict(title="Loss Given Default (%)", gridcolor="#21262d", ticksuffix="%"),
            yaxis=dict(title="Expected Loss ($)", gridcolor="#21262d", tickprefix="$"),
            height=320, margin=dict(t=10,b=10),
        )
        st.plotly_chart(fig_sens, use_container_width=True)
        st.caption(f"PD = {result['pd_prob']:.1%} (fixed) | EAD = ${loan_amnt:,} (fixed) | LGD varies 50%–100%")
else:
    st.info("👆 Fill in the borrower details above and click **Assess Loan** to get an instant risk assessment.")
