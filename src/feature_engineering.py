"""
src/feature_engineering.py
===========================
Phase 2 — Feature Engineering & Exploratory Analysis.

Creates derived features used across models and dashboard:
  - fico_avg, fico_band
  - dti_band
  - credit_age_years
  - loan_to_income
  - Saves EDA charts to reports/figures/

Usage:
    python src/feature_engineering.py
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

try:
    from src.data_preprocessing import validate_and_clean
except ImportError:
    from data_preprocessing import validate_and_clean

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE_DIR, "data", "loan_clean.csv")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ─── Aesthetic config ────────────────────────
sns.set_theme(style="darkgrid", palette="muted")
PALETTE = {"Non-Default": "#4CAF50", "Default": "#E53935"}
DEFAULT_COLOR = "#E53935"
SAFE_COLOR = "#4CAF50"
NEUTRAL_COLOR = "#1565C0"


# ─────────────────────────────────────────────
# Feature creation
# ─────────────────────────────────────────────

def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to the cleaned dataframe."""

    # FICO average (if raw columns still present)
    if "fico_range_low" in df.columns and "fico_range_high" in df.columns:
        df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
    elif "fico_avg" not in df.columns:
        df["fico_avg"] = np.nan

    # FICO band
    bins = [300, 579, 669, 739, 799, 850]
    labels = ["Poor\n(<580)", "Fair\n(580–669)", "Good\n(670–739)",
              "Very Good\n(740–799)", "Exceptional\n(800+)"]
    df["fico_band"] = pd.cut(df["fico_avg"], bins=bins, labels=labels, right=True)

    # DTI band
    df["dti_band"] = pd.cut(
        df["dti"],
        bins=[-np.inf, 15, 30, np.inf],
        labels=["Low\n(<15%)", "Medium\n(15–30%)", "High\n(>30%)"],
    )

    # Loan-to-income ratio
    if "annual_inc" in df.columns and df["annual_inc"].gt(0).any():
        df["loan_to_income"] = df["loan_amnt"] / df["annual_inc"].replace(0, np.nan)
    else:
        df["loan_to_income"] = np.nan

    # Income band
    if "annual_inc" in df.columns:
        df["income_band"] = pd.cut(
            df["annual_inc"],
            bins=[0, 40000, 70000, 100000, 150000, np.inf],
            labels=["<$40k", "$40–70k", "$70–100k", "$100–150k", ">$150k"],
        )

    print("✅  Derived features added: fico_avg, fico_band, dti_band, "
          "loan_to_income, income_band")
    return df


# ─────────────────────────────────────────────
# EDA charts
# ─────────────────────────────────────────────

def _save(fig: plt.Figure, name: str) -> None:
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"      Saved → {path}")


def plot_default_by_fico(df: pd.DataFrame) -> None:
    """Default rate by FICO band — bar chart."""
    if "fico_band" not in df.columns:
        return
    grp = df.groupby("fico_band", observed=True)["default"].mean().reset_index()
    grp.columns = ["fico_band", "default_rate"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(grp["fico_band"].astype(str), grp["default_rate"] * 100,
                  color=[DEFAULT_COLOR if v > 0.15 else SAFE_COLOR
                         for v in grp["default_rate"]],
                  edgecolor="white", width=0.6)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=10, fontweight="bold")
    ax.set_title("Default Rate by FICO Band", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("FICO Score Band", fontsize=11)
    ax.set_ylabel("Default Rate (%)", fontsize=11)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_ylim(0, grp["default_rate"].max() * 130)
    fig.tight_layout()
    _save(fig, "default_rate_by_fico.png")


def plot_default_by_dti(df: pd.DataFrame) -> None:
    """Default rate by DTI band — bar chart."""
    if "dti_band" not in df.columns:
        return
    grp = df.groupby("dti_band", observed=True)["default"].mean().reset_index()
    grp.columns = ["dti_band", "default_rate"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(grp["dti_band"].astype(str), grp["default_rate"] * 100,
                  color=NEUTRAL_COLOR, edgecolor="white", width=0.5)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=11, fontweight="bold")
    ax.set_title("Default Rate by DTI Band", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Debt-to-Income Band", fontsize=11)
    ax.set_ylabel("Default Rate (%)", fontsize=11)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_ylim(0, grp["default_rate"].max() * 135)
    fig.tight_layout()
    _save(fig, "default_rate_by_dti.png")


def plot_default_by_purpose(df: pd.DataFrame, raw_df: pd.DataFrame = None) -> None:
    """Default rate by loan purpose — horizontal bar chart."""
    # Try to use the raw string purpose from a pre-encoded frame
    purpose_col = "purpose"
    if purpose_col not in df.columns:
        return

    grp = df.groupby(purpose_col)["default"].mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [DEFAULT_COLOR if v > 0.20 else NEUTRAL_COLOR for v in grp.values]
    bars = ax.barh(grp.index.astype(str), grp.values * 100,
                   color=colors, edgecolor="white", height=0.65)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_title("Default Rate by Loan Purpose", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Default Rate (%)", fontsize=11)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter())
    fig.tight_layout()
    _save(fig, "default_rate_by_purpose.png")


def plot_int_rate_vs_fico(df: pd.DataFrame) -> None:
    """Interest rate vs FICO score scatter (sampled for speed)."""
    if "int_rate" not in df.columns or "fico_avg" not in df.columns:
        return
    sample = df.sample(min(15_000, len(df)), random_state=42)

    fig, ax = plt.subplots(figsize=(9, 5))
    scatter = ax.scatter(
        sample["fico_avg"], sample["int_rate"],
        c=sample["default"], cmap="RdYlGn_r",
        alpha=0.35, s=8, linewidths=0,
    )
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Default (1) / Non-Default (0)", fontsize=9)
    ax.set_title("Interest Rate vs FICO Score (colour = default status)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("FICO Score (avg)", fontsize=11)
    ax.set_ylabel("Interest Rate (%)", fontsize=11)
    fig.tight_layout()
    _save(fig, "int_rate_vs_fico.png")


def plot_loan_amount_distribution(df: pd.DataFrame) -> None:
    """Loan amount distribution by default status — KDE overlay."""
    if "loan_amnt" not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for val, label, color in [(0, "Non-Default", SAFE_COLOR),
                               (1, "Default", DEFAULT_COLOR)]:
        subset = df.loc[df["default"] == val, "loan_amnt"]
        subset.plot.kde(ax=ax, label=label, color=color, linewidth=2.2)
    ax.set_title("Loan Amount Distribution by Default Status",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Loan Amount ($)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.legend(fontsize=10)
    fig.tight_layout()
    _save(fig, "loan_amnt_distribution.png")


def plot_income_vs_default(df: pd.DataFrame) -> None:
    """Default rate by income band — bar chart."""
    if "income_band" not in df.columns:
        return
    grp = df.groupby("income_band", observed=True)["default"].mean().reset_index()
    grp.columns = ["income_band", "default_rate"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(grp["income_band"].astype(str), grp["default_rate"] * 100,
                  color=NEUTRAL_COLOR, edgecolor="white", width=0.55)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=10, fontweight="bold")
    ax.set_title("Default Rate by Annual Income Band",
                 fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Annual Income Band", fontsize=11)
    ax.set_ylabel("Default Rate (%)", fontsize=11)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_ylim(0, grp["default_rate"].max() * 135)
    fig.tight_layout()
    _save(fig, "default_rate_by_income.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Correlation heatmap for top numeric features."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    top_cols = [c for c in [
        "default", "fico_avg", "dti", "annual_inc", "loan_amnt",
        "int_rate", "revol_util", "delinq_2yrs", "open_acc",
        "loan_to_income", "term",
    ] if c in numeric_cols][:12]

    corr = df[top_cols].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", ax=ax,
                cmap="coolwarm", center=0, linewidths=0.5,
                annot_kws={"size": 9})
    ax.set_title("Feature Correlation Heatmap",
                 fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    _save(fig, "correlation_heatmap.png")


def generate_all_eda_charts(df: pd.DataFrame) -> None:
    """Generate and save all EDA visualisations."""
    print("\n📊  Generating EDA charts …")
    plot_default_by_fico(df)
    plot_default_by_dti(df)
    plot_default_by_purpose(df)
    plot_int_rate_vs_fico(df)
    plot_loan_amount_distribution(df)
    plot_income_vs_default(df)
    plot_correlation_heatmap(df)
    print(f"✅  All EDA charts saved to {FIG_DIR}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def run_feature_engineering() -> pd.DataFrame:
    print("=" * 55)
    print("  Credit Risk — Feature Engineering & EDA")
    print("=" * 55)

    if not os.path.exists(CLEAN_PATH):
        raise FileNotFoundError(
            f"Cleaned dataset not found at {CLEAN_PATH}. "
            "Run src/data_preprocessing.py first."
        )

    df = pd.read_csv(CLEAN_PATH, low_memory=False)
    print(f"Loaded {len(df):,} rows × {df.shape[1]} columns")

    df = add_derived_features(df)
    generate_all_eda_charts(df)

    # Clean NaNs introduced by derived features
    df = validate_and_clean(df, label="loan_features.csv")

    # Save enriched dataset
    enriched_path = os.path.join(BASE_DIR, "data", "loan_features.csv")
    df.to_csv(enriched_path, index=False)
    print(f"\n✅  Feature-enriched dataset saved to {enriched_path}")
    return df


if __name__ == "__main__":
    run_feature_engineering()
