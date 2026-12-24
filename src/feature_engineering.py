"""
src/feature_engineering.py
==========================
Phase 2 - Feature engineering and exploratory charts.

add_model_features() is the single definition of the derived model inputs. It is
used for training, batch scoring and the dashboard form, so they cannot differ.
add_bands() creates groupings for charts only; the model never sees them.

Usage:
    python src/feature_engineering.py
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.data_preprocessing import RAW_CATEGORICAL, RAW_NUMERIC

CLEAN_PATH = os.path.join(BASE_DIR, "data", "loan_clean.csv")
FEATURES_PATH = os.path.join(BASE_DIR, "data", "loan_features.csv")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ─── Model inputs ────────────────────────────
NUMERIC_FEATURES = [
    c for c in RAW_NUMERIC if c not in ("fico_range_low", "fico_range_high")
] + ["fico_avg", "loan_to_income", "credit_history_years", "emp_length_missing"]
CATEGORICAL_FEATURES = list(RAW_CATEGORICAL)
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ─── Aesthetic config ────────────────────────
sns.set_theme(style="darkgrid", palette="muted")
PALETTE = {"Non-Default": "#4CAF50", "Default": "#E53935"}
DEFAULT_COLOR = "#E53935"
SAFE_COLOR = "#4CAF50"
NEUTRAL_COLOR = "#1565C0"


# ─────────────────────────────────────────────
# Feature creation
# ─────────────────────────────────────────────

def add_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived model inputs. Row-wise only: nothing is estimated."""
    df = df.copy()
    if {"fico_range_low", "fico_range_high"} <= set(df.columns):
        df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
    income = df["annual_inc"].where(df["annual_inc"] > 0)
    df["loan_to_income"] = df["loan_amnt"] / income
    # No stated employment is informative, so it must not look like the median
    if "emp_length" in df.columns:
        df["emp_length_missing"] = df["emp_length"].isna().astype("float32")
    return df


def add_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Add FICO / DTI / income bands for charts (not model inputs)."""
    df = df.copy()
    df["fico_band"] = pd.cut(
        df["fico_avg"], bins=[300, 580, 670, 740, 800, 851], right=False,
        labels=["Poor (<580)", "Fair (580-669)", "Good (670-739)",
                "Very Good (740-799)", "Exceptional (800+)"],
    )
    df["dti_band"] = pd.cut(
        df["dti"], bins=[-np.inf, 15, 30, np.inf],
        labels=["Low (<=15%)", "Medium (15-30%)", "High (>30%)"],
    )
    df["income_band"] = pd.cut(
        df["annual_inc"], bins=[0, 40_000, 70_000, 100_000, 150_000, np.inf],
        labels=["<=$40k", "$40-70k", "$70-100k", "$100-150k", ">$150k"],
    )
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


def plot_default_by_purpose(df: pd.DataFrame) -> None:
    """Default rate by loan purpose — horizontal bar chart."""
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
        subset = subset.sample(min(20_000, len(subset)), random_state=42)
        sns.kdeplot(x=subset, ax=ax, label=label, color=color, linewidth=2.2)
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

    df = add_model_features(pd.read_csv(CLEAN_PATH))
    print(f"Loaded {len(df):,} rows")
    generate_all_eda_charts(add_bands(df))

    df = df[FEATURES + ["default", "issue_year"]]
    df.to_csv(FEATURES_PATH, index=False)
    print(f"\n✅  Model dataset saved to {FEATURES_PATH}")
    return df


if __name__ == "__main__":
    run_feature_engineering()
