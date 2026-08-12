"""
dashboard/app.py
================
Credit Risk & Expected Loss Analytics Platform
Streamlit multi-page dashboard entry point.

Pages:
  1. Executive Overview
  2. Risk Segmentation
  3. Borrower Analysis
  4. Model Performance
  5. Individual Loan Assessment

Usage:
    streamlit run dashboard/app.py
"""

import streamlit as st

# ── Page config (must be first Streamlit call) ──
st.set_page_config(
    page_title="Credit Risk Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Navigation ──────────────────────────────────
pg = st.navigation(
    [
        st.Page("pages/1_Executive_Overview.py",   title="Executive Overview",     icon="📊"),
        st.Page("pages/2_Risk_Segmentation.py",    title="Risk Segmentation",       icon="🎯"),
        st.Page("pages/3_Borrower_Analysis.py",    title="Borrower Analysis",       icon="👤"),
        st.Page("pages/4_Model_Performance.py",    title="Model Performance",       icon="📈"),
        st.Page("pages/5_Loan_Assessment.py",      title="Individual Loan Assessment", icon="🔍"),
    ]
)

# ── Global CSS ───────────────────────────────────
st.markdown("""
<style>
/* ── Import Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Dark sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #161b22 100%);
}
[data-testid="stSidebar"] * {
    color: #e6edf3 !important;
}

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1e2430 0%, #252d3d 100%);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 16px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.3);
}
[data-testid="metric-container"] label {
    color: #8b949e !important;
    font-size: 0.78rem !important;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
[data-testid="stMetricValue"] {
    color: #e6edf3 !important;
    font-size: 1.7rem !important;
    font-weight: 700;
}

/* ── Section headers ── */
h1 { color: #e6edf3; }
h2 { color: #cdd9e5; border-bottom: 2px solid #21262d; padding-bottom: 8px; }
h3 { color: #adbac7; }

/* ── Tabs ── */
[data-baseweb="tab-list"] {
    gap: 8px;
    background: transparent;
}
[data-baseweb="tab"] {
    border-radius: 8px;
    padding: 8px 20px;
    font-weight: 600;
}

/* ── Disclaimer banner ── */
.disclaimer {
    background: rgba(255, 152, 0, 0.12);
    border: 1px solid rgba(255, 152, 0, 0.4);
    border-radius: 8px;
    padding: 10px 16px;
    font-size: 0.82rem;
    color: #FFB74D;
    margin-bottom: 16px;
}

/* ── Risk badge ── */
.badge-low    { background:#1b5e20; color:#A5D6A7; border-radius:6px; padding:4px 12px; font-weight:700; }
.badge-medium { background:#e65100; color:#FFCCBC; border-radius:6px; padding:4px 12px; font-weight:700; }
.badge-high   { background:#b71c1c; color:#FFCDD2; border-radius:6px; padding:4px 12px; font-weight:700; }

/* ── General containers ── */
.stApp { background: #0d1117; }
.block-container { padding-top: 2rem; }
</style>
""", unsafe_allow_html=True)

pg.run()
