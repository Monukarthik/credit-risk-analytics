"""
src/expected_loss.py
====================
Phase 5 - Expected Loss: EL = PD x LGD x EAD

  PD   probability of default, from the model
  LGD  share of the balance still owed at default that is never recovered
  EAD  balance still owed at default = loan amount x EAD_FACTOR

Both defaults are averages over the charged-off loans in this dataset, which
owed 72% of the original amount at default and lost 91% of that balance after
net recoveries. They are portfolio averages, not loan-level estimates.

Usage:
    python src/expected_loss.py
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
SUMMARY_PATH = os.path.join(BASE_DIR, "models", "expected_loss.json")
os.makedirs(FIG_DIR, exist_ok=True)

DEFAULT_LGD = 0.90
EAD_FACTOR = 0.72

# Illustrative policy boundaries, not a real lender's
PD_LOW_THRESHOLD = 0.15
PD_HIGH_THRESHOLD = 0.35
SEGMENTS = ["Low", "Medium", "High"]
SEGMENT_COLORS = {"Low": "#4CAF50", "Medium": "#FF9800", "High": "#E53935"}


def exposure_at_default(loan_amnt):
    """Expected balance still owed if the loan defaults."""
    return loan_amnt * EAD_FACTOR


def compute_expected_loss(pd_probs, loan_amnt, lgd: float = DEFAULT_LGD):
    """Expected Loss in dollars, per loan."""
    return pd_probs * lgd * exposure_at_default(loan_amnt)


def assign_risk_segment(pd_prob: float) -> str:
    if pd_prob < PD_LOW_THRESHOLD:
        return "Low"
    return "Medium" if pd_prob < PD_HIGH_THRESHOLD else "High"


def recommendation(pd_prob: float) -> str:
    return {"Low": "✅ Approve", "Medium": "🔍 Review", "High": "❌ Reject"}[
        assign_risk_segment(pd_prob)
    ]


def single_loan_el(pd_prob: float, loan_amnt: float, lgd: float = DEFAULT_LGD) -> dict:
    """Expected Loss breakdown for one loan."""
    el = compute_expected_loss(pd_prob, loan_amnt, lgd)
    return {
        "PD": pd_prob, "LGD": lgd, "EAD ($)": exposure_at_default(loan_amnt),
        "Expected Loss ($)": el,
        "EL Rate (% of loan)": el / loan_amnt * 100 if loan_amnt > 0 else 0.0,
        "Risk Segment": assign_risk_segment(pd_prob),
        "Decision": recommendation(pd_prob),
    }


def build_portfolio_df(model, df: pd.DataFrame, lgd: float = DEFAULT_LGD) -> pd.DataFrame:
    """Add pd_prob, risk_segment and expected_loss to a set of loans."""
    from src.predict import predict_pd
    df = df.copy()
    df["pd_prob"] = predict_pd(model, df)
    df["risk_segment"] = pd.cut(
        df["pd_prob"], [-np.inf, PD_LOW_THRESHOLD, PD_HIGH_THRESHOLD, np.inf],
        labels=SEGMENTS, right=False,
    )
    df["expected_loss"] = compute_expected_loss(df["pd_prob"], df["loan_amnt"], lgd)
    return df


def portfolio_summary(df: pd.DataFrame) -> dict:
    lent, el = float(df["loan_amnt"].sum()), float(df["expected_loss"].sum())
    return {
        "total_loans": len(df), "total_lent": lent, "total_expected_loss": el,
        "el_rate_pct": el / lent * 100, "avg_pd": float(df["pd_prob"].mean()),
        "default_rate": float(df["default"].mean()),
    }


def risk_segmentation_table(df: pd.DataFrame) -> pd.DataFrame:
    """Loans, predicted PD, actual default rate and Expected Loss by segment."""
    table = df.groupby("risk_segment", observed=False).agg(**{
        "# Loans": ("pd_prob", "size"),
        "Avg PD": ("pd_prob", "mean"),
        "Actual Default Rate": ("default", "mean"),
        "Total Lent ($)": ("loan_amnt", "sum"),
        "Expected Loss ($)": ("expected_loss", "sum"),
    })
    table["EL Rate"] = table["Expected Loss ($)"] / table["Total Lent ($)"]
    return table.rename_axis("Risk Segment").reset_index()


def lgd_sensitivity(pd_prob: float, loan_amnt: float, lgd_range=(0.5, 1.0)) -> pd.DataFrame:
    """Expected Loss for one loan across a range of LGD assumptions."""
    lgds = np.linspace(*lgd_range, 11)
    return pd.DataFrame({
        "LGD": lgds, "EL ($)": [compute_expected_loss(pd_prob, loan_amnt, v) for v in lgds],
    })


def plot_el_by_segment(df: pd.DataFrame) -> None:
    totals = df.groupby("risk_segment", observed=False)["expected_loss"].sum() / 1e6
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(SEGMENTS, totals.reindex(SEGMENTS),
                  color=[SEGMENT_COLORS[s] for s in SEGMENTS], width=0.5)
    ax.bar_label(bars, fmt="$%.1fM", padding=5)
    ax.set(title="Expected Loss by Risk Segment (test set)", xlabel="Risk segment",
           ylabel="Expected Loss ($ millions)")
    ax.margins(y=0.15)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "el_by_segment.png"), dpi=150)
    plt.close(fig)


def plot_pd_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(df["pd_prob"], bins=50, color="#1565C0", edgecolor="white")
    for x, seg in ((PD_LOW_THRESHOLD, "Low"), (PD_HIGH_THRESHOLD, "High")):
        ax.axvline(x, color=SEGMENT_COLORS[seg], ls="--", label=f"Threshold {x:.0%}")
    ax.set(title="Predicted default probability (test set)",
           xlabel="Probability of default", ylabel="Number of loans")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "pd_distribution.png"), dpi=150)
    plt.close(fig)


def run_expected_loss():
    """Score the held-out test loans and save the portfolio summary."""
    from src.predict import load_model
    from src.train import TEST_PATH
    print("=" * 55)
    print("  Credit Risk — Expected Loss Engine")
    print("=" * 55)

    portfolio = build_portfolio_df(load_model(), pd.read_csv(TEST_PATH))
    kpis = portfolio_summary(portfolio)
    table = risk_segmentation_table(portfolio)
    print(f"  Loans          : {kpis['total_loans']:,}")
    print(f"  Total lent     : ${kpis['total_lent']:,.0f}")
    print(f"  Expected Loss  : ${kpis['total_expected_loss']:,.0f} "
          f"({kpis['el_rate_pct']:.2f}% of lending)")
    print(f"  Avg PD         : {kpis['avg_pd']:.2%} (actual {kpis['default_rate']:.2%})\n")
    print(table.to_string(index=False))

    with open(SUMMARY_PATH, "w") as f:
        json.dump({"summary": kpis, "segments": json.loads(table.to_json(orient="records"))},
                  f, indent=2)
    plot_el_by_segment(portfolio)
    plot_pd_distribution(portfolio)
    print("\n✅  Expected Loss complete.")
    return portfolio


if __name__ == "__main__":
    run_expected_loss()
