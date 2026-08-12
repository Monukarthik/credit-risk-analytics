"""
src/explainability.py
=====================
Phase 4 — SHAP-based Model Explainability.

Generates:
  - Global SHAP summary (beeswarm) plot  → reports/figures/shap_summary.png
  - Global SHAP bar plot                 → reports/figures/shap_bar.png
  - SHAP dependence plots for top-5 features
  - Local waterfall plot for any individual loan

Also exposes explain_single() for live use in the dashboard.

Usage:
    python src/explainability.py
"""

import os
import warnings
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import shap

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH = os.path.join(BASE_DIR, "data", "loan_features.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "loan_clean.csv")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

EXCLUDE_COLS = [
    "default", "fico_band", "dti_band", "income_band", "loan_status",
]

# Number of background samples for SHAP (TreeExplainer doesn't need many)
SHAP_SAMPLE_SIZE = 5_000


# ─────────────────────────────────────────────
# Load artefacts
# ─────────────────────────────────────────────

def load_xgb_model():
    """Load XGBoost model (preferred for SHAP TreeExplainer)."""
    xgb_path = os.path.join(MODELS_DIR, "xgboost.joblib")
    best_path = os.path.join(MODELS_DIR, "best_model.joblib")
    path = xgb_path if os.path.exists(xgb_path) else best_path

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at {path}. Run src/train.py first."
        )
    model = joblib.load(path)
    return model


def load_feature_names() -> list:
    path = os.path.join(MODELS_DIR, "feature_names.json")
    with open(path) as f:
        return json.load(f)


def load_sample_data(feature_names: list, n: int = SHAP_SAMPLE_SIZE) -> pd.DataFrame:
    data_path = DATA_PATH if os.path.exists(DATA_PATH) else CLEAN_PATH
    df = pd.read_csv(data_path, low_memory=False)
    obj_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    drop = [c for c in EXCLUDE_COLS + obj_cols if c in df.columns]
    df = df.drop(columns=drop)

    # Align to feature names
    X = pd.DataFrame(0.0, index=df.index, columns=feature_names)
    common = [c for c in feature_names if c in df.columns]
    X[common] = df[common].values
    X = X.dropna()

    return X.sample(min(n, len(X)), random_state=42)


# ─────────────────────────────────────────────
# Build SHAP explainer
# ─────────────────────────────────────────────

def build_explainer(model) -> shap.TreeExplainer:
    """
    Build a TreeExplainer for XGBoost.
    Falls back to shap.Explainer for sklearn Pipelines (LR/RF).
    """
    try:
        # For raw XGBClassifier
        explainer = shap.TreeExplainer(model)
    except Exception:
        # For sklearn Pipelines wrapping XGBoost or other estimators
        try:
            explainer = shap.TreeExplainer(model.named_steps.get("clf", model))
        except Exception:
            explainer = shap.Explainer(model)
    return explainer


def compute_shap_values(explainer, X_sample: pd.DataFrame):
    """Compute SHAP values; return shap_values array and Explanation object."""
    shap_explanation = explainer(X_sample)
    try:
        shap_vals = shap_explanation.values
        if shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]  # binary classification → class 1
    except Exception:
        shap_vals = explainer.shap_values(X_sample)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
    return shap_vals, shap_explanation


# ─────────────────────────────────────────────
# Global SHAP plots
# ─────────────────────────────────────────────

def plot_shap_summary(shap_vals: np.ndarray, X_sample: pd.DataFrame) -> None:
    """Beeswarm summary plot — saved to reports/figures/shap_summary.png."""
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(
        shap_vals, X_sample,
        max_display=20,
        show=False,
        plot_size=None,
    )
    plt.title("SHAP Summary Plot — Feature Impact on Default Probability",
              fontsize=13, fontweight="bold", pad=12)
    path = os.path.join(FIG_DIR, "shap_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊  SHAP summary plot saved → {path}")


def plot_shap_bar(shap_vals: np.ndarray, X_sample: pd.DataFrame) -> None:
    """Bar plot of mean absolute SHAP values — top 20 features."""
    mean_abs = np.abs(shap_vals).mean(axis=0)
    idx = np.argsort(mean_abs)[::-1][:20]
    features = X_sample.columns[idx].tolist()
    values = mean_abs[idx].tolist()

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(features[::-1], values[::-1], color="#1565C0", edgecolor="white")
    ax.set_title("Top 20 Features by Mean |SHAP| Value",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Mean |SHAP value|", fontsize=11)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "shap_bar.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊  SHAP bar plot saved → {path}")


def plot_shap_dependence(
    shap_vals: np.ndarray, X_sample: pd.DataFrame, top_n: int = 5
) -> None:
    """Dependence plots for the top-N most important features."""
    mean_abs = np.abs(shap_vals).mean(axis=0)
    top_features = X_sample.columns[np.argsort(mean_abs)[::-1][:top_n]].tolist()

    for feat in top_features:
        fig, ax = plt.subplots(figsize=(8, 5))
        feat_idx = X_sample.columns.get_loc(feat)
        shap.dependence_plot(
            feat_idx, shap_vals, X_sample,
            show=False, ax=ax,
        )
        ax.set_title(f"SHAP Dependence — {feat}", fontsize=12, fontweight="bold")
        path = os.path.join(FIG_DIR, f"shap_dependence_{feat}.png")
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"📊  Dependence plot saved → {path}")


# ─────────────────────────────────────────────
# Local explanation (single loan)
# ─────────────────────────────────────────────

def explain_single(
    explainer,
    input_df: pd.DataFrame,
    feature_names: list,
) -> dict:
    """
    Compute SHAP explanation for a single loan prediction.

    Parameters
    ----------
    input_df : pd.DataFrame
        Single-row dataframe (from predict.predict_single).

    Returns
    -------
    dict with:
      - shap_values    : np.ndarray shape (n_features,)
      - expected_value : float
      - top_drivers    : list of (feature, shap_value) sorted by |shap|
      - matplotlib_fig : plt.Figure (waterfall plot)
    """
    X = input_df[feature_names]

    explanation = explainer(X)
    try:
        sv = explanation.values[0]
        if sv.ndim > 1:
            sv = sv[:, 1]
        ev = explanation.base_values[0]
        if isinstance(ev, np.ndarray):
            ev = ev[1]
    except Exception:
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1][0]
        else:
            sv = sv[0]
        ev = explainer.expected_value
        if isinstance(ev, (list, np.ndarray)):
            ev = ev[1]

    # Top drivers sorted by absolute SHAP value
    top_drivers = sorted(
        zip(feature_names, sv.tolist()),
        key=lambda x: abs(x[1]),
        reverse=True,
    )[:10]

    # Waterfall plot
    fig, ax = plt.subplots(figsize=(10, 6))
    top_n = 12
    feat_labels = [d[0] for d in top_drivers[:top_n]]
    feat_vals = [d[1] for d in top_drivers[:top_n]]

    colors = ["#E53935" if v > 0 else "#4CAF50" for v in feat_vals]
    y_pos = range(len(feat_labels))
    ax.barh(y_pos, feat_vals[::-1], color=colors[::-1], edgecolor="white", height=0.6)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(feat_labels[::-1], fontsize=10)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="-")
    ax.set_title("SHAP Waterfall — Risk Drivers for This Loan",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("SHAP Value (→ increases default risk)", fontsize=11)
    ax.annotate(
        "Red = increases risk  |  Green = decreases risk",
        xy=(0.5, -0.12), xycoords="axes fraction",
        ha="center", fontsize=9, color="gray",
    )
    fig.tight_layout()

    return {
        "shap_values": sv,
        "expected_value": ev,
        "top_drivers": top_drivers,
        "matplotlib_fig": fig,
    }


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def run_explainability():
    print("=" * 55)
    print("  Credit Risk — SHAP Explainability")
    print("=" * 55)

    model = load_xgb_model()
    feature_names = load_feature_names()

    print("Loading sample data …")
    X_sample = load_sample_data(feature_names)
    print(f"Sample size: {len(X_sample):,} rows")

    print("\nBuilding SHAP TreeExplainer …")
    explainer = build_explainer(model)

    print("Computing SHAP values …")
    shap_vals, _ = compute_shap_values(explainer, X_sample)

    print("\nGenerating global plots …")
    plot_shap_summary(shap_vals, X_sample)
    plot_shap_bar(shap_vals, X_sample)
    plot_shap_dependence(shap_vals, X_sample)

    print("\n✅  Explainability complete.")


if __name__ == "__main__":
    run_explainability()
