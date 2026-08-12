"""
src/expected_loss.py
====================
Expected Loss Engine — EL = PD × LGD × EAD

Components:
  PD  — Probability of Default (model output)
  LGD — Loss Given Default (default 0.90 for unsecured personal loans)
  EAD — Exposure at Default (loan_amnt as proxy)

Functions:
  compute_expected_loss()    — per-loan EL
  portfolio_summary()        — aggregate portfolio EL table
  risk_segmentation_table()  — EL by Low/Medium/High segment
  recommendation()           — Approve / Review / Reject per loan

Usage:
    python src/expected_loss.py
"""

import os
import warnings
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH = os.path.join(BASE_DIR, "data", "loan_features.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "loan_clean.csv")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ─── Thresholds (configurable) ───────────────
PD_LOW_THRESHOLD = 0.15
PD_HIGH_THRESHOLD = 0.35
DEFAULT_LGD = 0.90   # Unsecured personal loans: ~10% empirical recovery

EXCLUDE_COLS = [
    "default", "fico_band", "dti_band", "income_band", "loan_status",
]


# ─────────────────────────────────────────────
# Core EL functions
# ─────────────────────────────────────────────

def compute_expected_loss(
    pd_probs: np.ndarray,
    loan_amnt: np.ndarray,
    lgd: float = DEFAULT_LGD,
) -> np.ndarray:
    """
    Compute Expected Loss per loan.

    EL = PD × LGD × EAD

    Parameters
    ----------
    pd_probs  : array of PD values (0–1)
    loan_amnt : array of loan amounts (EAD proxy)
    lgd       : Loss Given Default (default 0.90)

    Returns
    -------
    np.ndarray of EL values ($)
    """
    return pd_probs * lgd * loan_amnt


def assign_risk_segment(pd_prob: float) -> str:
    """Assign Low / Medium / High risk segment based on PD."""
    if pd_prob < PD_LOW_THRESHOLD:
        return "Low"
    elif pd_prob < PD_HIGH_THRESHOLD:
        return "Medium"
    else:
        return "High"


def recommendation(pd_prob: float) -> str:
    """Return Approve / Review / Reject decision."""
    if pd_prob < PD_LOW_THRESHOLD:
        return "✅ Approve"
    elif pd_prob < PD_HIGH_THRESHOLD:
        return "🔍 Review"
    else:
        return "❌ Reject"


def single_loan_el(
    pd_prob: float,
    loan_amnt: float,
    lgd: float = DEFAULT_LGD,
) -> dict:
    """
    Full EL breakdown for one loan.

    Returns
    -------
    dict with pd, lgd, ead, el, risk_segment, decision
    """
    ead = loan_amnt
    el = pd_prob * lgd * ead
    return {
        "PD": pd_prob,
        "LGD": lgd,
        "EAD ($)": ead,
        "Expected Loss ($)": el,
        "EL Rate (%)": el / ead * 100 if ead > 0 else 0,
        "Risk Segment": assign_risk_segment(pd_prob),
        "Decision": recommendation(pd_prob),
    }


# ─────────────────────────────────────────────
# Portfolio-level aggregation
# ─────────────────────────────────────────────

def build_portfolio_df(
    model,
    feature_names: list,
    df: pd.DataFrame,
    lgd: float = DEFAULT_LGD,
) -> pd.DataFrame:
    """
    Add PD, risk segment, and EL columns to the portfolio dataframe.
    """
    obj_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    drop = [c for c in EXCLUDE_COLS + obj_cols if c in df.columns]

    X = pd.DataFrame(0.0, index=df.index, columns=feature_names)
    common = [c for c in feature_names if c in df.columns and c not in drop]
    X[common] = df[common].values
    X = X.fillna(0.0)  # fill any NaNs from real data with 0 (safe for all models)

    df = df.copy()
    df["pd_prob"] = model.predict_proba(X)[:, 1]
    df["risk_segment"] = df["pd_prob"].apply(assign_risk_segment)
    df["lgd"] = lgd
    df["ead"] = df.get("loan_amnt", df.get("funded_amnt", 10_000))
    df["expected_loss"] = compute_expected_loss(
        df["pd_prob"].values, df["ead"].values, lgd
    )
    return df


def portfolio_summary(df_portfolio: pd.DataFrame) -> dict:
    """High-level portfolio KPIs."""
    total_loans = len(df_portfolio)
    total_exposure = df_portfolio["ead"].sum()
    total_el = df_portfolio["expected_loss"].sum()
    avg_pd = df_portfolio["pd_prob"].mean()
    default_rate = (df_portfolio.get("default", pd.Series(dtype=float)) == 1).mean()

    return {
        "total_loans": total_loans,
        "total_exposure": total_exposure,
        "total_expected_loss": total_el,
        "el_rate_pct": total_el / total_exposure * 100 if total_exposure > 0 else 0,
        "avg_pd": avg_pd,
        "default_rate": default_rate,
    }


def risk_segmentation_table(df_portfolio: pd.DataFrame) -> pd.DataFrame:
    """
    Portfolio EL broken down by risk segment (Low / Medium / High).

    Returns a summary DataFrame.
    """
    grp = df_portfolio.groupby("risk_segment").agg(
        Loans=("pd_prob", "count"),
        Avg_PD=("pd_prob", "mean"),
        Total_Exposure=("ead", "sum"),
        Total_EL=("expected_loss", "sum"),
    ).reset_index()

    grp["EL_Rate_%"] = grp["Total_EL"] / grp["Total_Exposure"] * 100
    grp["Avg_PD"] = grp["Avg_PD"].round(4)
    grp["EL_Rate_%"] = grp["EL_Rate_%"].round(2)
    grp.columns = [
        "Risk Segment", "# Loans", "Avg PD",
        "Total Exposure ($)", "Expected Loss ($)", "EL Rate (%)",
    ]

    # Sort order
    order = {"Low": 0, "Medium": 1, "High": 2}
    grp["_ord"] = grp["Risk Segment"].map(order)
    grp = grp.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)
    return grp


def plot_el_by_segment(df_portfolio: pd.DataFrame) -> None:
    """Bar chart of Expected Loss by risk segment."""
    seg_grp = df_portfolio.groupby("risk_segment")["expected_loss"].sum()
    seg_order = [s for s in ["Low", "Medium", "High"] if s in seg_grp.index]
    seg_grp = seg_grp.loc[seg_order]

    colors = {"Low": "#4CAF50", "Medium": "#FF9800", "High": "#E53935"}
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        seg_grp.index,
        seg_grp.values / 1e6,
        color=[colors[s] for s in seg_grp.index],
        edgecolor="white", width=0.5,
    )
    ax.bar_label(bars, fmt="$%.1fM", padding=5, fontsize=10, fontweight="bold")
    ax.set_title("Portfolio Expected Loss by Risk Segment",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Risk Segment")
    ax.set_ylabel("Expected Loss ($ Millions)")
    ax.set_ylim(0, seg_grp.max() / 1e6 * 1.25)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "el_by_segment.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊  EL by segment chart saved → {path}")


def plot_pd_distribution(df_portfolio: pd.DataFrame) -> None:
    """Histogram of PD distribution across portfolio."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(df_portfolio["pd_prob"], bins=50, color="#1565C0", edgecolor="white",
            alpha=0.8)
    ax.axvline(PD_LOW_THRESHOLD, color="#4CAF50", linewidth=2,
               linestyle="--", label=f"Low/Medium threshold ({PD_LOW_THRESHOLD})")
    ax.axvline(PD_HIGH_THRESHOLD, color="#E53935", linewidth=2,
               linestyle="--", label=f"Medium/High threshold ({PD_HIGH_THRESHOLD})")
    ax.set_title("Portfolio PD Distribution", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Probability of Default")
    ax.set_ylabel("Number of Loans")
    ax.legend(fontsize=9)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "pd_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊  PD distribution chart saved → {path}")


# ─────────────────────────────────────────────
# Sensitivity analysis
# ─────────────────────────────────────────────

def lgd_sensitivity(pd_prob: float, ead: float, lgd_range=(0.5, 1.0)) -> pd.DataFrame:
    """
    Show how EL changes across a range of LGD assumptions for one loan.

    Used in the dashboard LGD sensitivity slider.
    """
    lgd_vals = np.linspace(lgd_range[0], lgd_range[1], 11)
    rows = [
        {"LGD": lgd, "EL ($)": pd_prob * lgd * ead}
        for lgd in lgd_vals
    ]
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def run_expected_loss():
    print("=" * 55)
    print("  Credit Risk — Expected Loss Engine")
    print("=" * 55)

    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    feature_path = os.path.join(MODELS_DIR, "feature_names.json")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run src/train.py first."
        )

    model = joblib.load(model_path)
    with open(feature_path) as f:
        feature_names = json.load(f)

    data_path = DATA_PATH if os.path.exists(DATA_PATH) else CLEAN_PATH
    print(f"Loading data from {data_path} …")
    df = pd.read_csv(data_path, low_memory=False, nrows=50_000)

    print("Computing portfolio EL …")
    df_portfolio = build_portfolio_df(model, feature_names, df)
    kpis = portfolio_summary(df_portfolio)

    print("\n📊  PORTFOLIO SUMMARY")
    print(f"  Total Loans      : {kpis['total_loans']:,}")
    print(f"  Total Exposure   : ${kpis['total_exposure']:>15,.0f}")
    print(f"  Total EL         : ${kpis['total_expected_loss']:>15,.0f}")
    print(f"  EL Rate          : {kpis['el_rate_pct']:.2f}%")
    print(f"  Avg PD           : {kpis['avg_pd']:.2%}")

    seg_table = risk_segmentation_table(df_portfolio)
    print("\n📋  RISK SEGMENTATION TABLE")
    print(seg_table.to_string(index=False))

    # Example single loan
    ex = single_loan_el(pd_prob=0.25, loan_amnt=15_000)
    print("\n💡  EXAMPLE SINGLE LOAN (PD=25%, Loan=$15,000, LGD=90%)")
    for k, v in ex.items():
        if isinstance(v, float):
            print(f"  {k:25s}: {v:>12.4f}")
        else:
            print(f"  {k:25s}: {v}")

    plot_el_by_segment(df_portfolio)
    plot_pd_distribution(df_portfolio)

    print("\n✅  Expected Loss engine complete.")


if __name__ == "__main__":
    run_expected_loss()
