"""
src/explainability.py
=====================
Phase 4 - SHAP explanations for the model that is actually used for scoring.

Works for tree models (TreeExplainer) and Logistic Regression (LinearExplainer).
One-hot columns are summed back into their original feature, so `purpose` is one
driver rather than fourteen.

Usage:
    python src/explainability.py
"""

import json
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.feature_engineering import CATEGORICAL_FEATURES, FEATURES
from src.predict import load_model
from src.train import TEST_PATH, to_model_frame

MODELS_DIR = os.path.join(BASE_DIR, "models")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
DRIVERS_PATH = os.path.join(MODELS_DIR, "shap_importance.json")
os.makedirs(FIG_DIR, exist_ok=True)

SHAP_SAMPLE_SIZE = 5_000


def _source_feature(column: str) -> str:
    """Map an encoded column (purpose_car) back to its feature (purpose)."""
    for feature in CATEGORICAL_FEATURES:
        if column.startswith(feature + "_"):
            return feature
    return column


def build_explainer(model):
    """SHAP explainer for the classifier inside a saved pipeline."""
    clf = model.named_steps["clf"]
    if isinstance(clf, LogisticRegression):
        background = joblib.load(os.path.join(MODELS_DIR, "shap_background.joblib"))
        return shap.LinearExplainer(clf, model.named_steps["prep"].transform(background))
    return shap.TreeExplainer(clf)


def compute_shap_values(explainer, model, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP values, one column per original feature."""
    prep = model.named_steps["prep"]
    values = np.asarray(explainer.shap_values(prep.transform(X).astype("float32")))
    if values.ndim == 3:            # (rows, columns, classes) -> class 1
        values = values[:, :, 1]
    encoded = pd.DataFrame(values, index=X.index, columns=prep.get_feature_names_out())
    return encoded.T.groupby(_source_feature).sum().T.reindex(columns=FEATURES)


def load_sample_data(n: int = SHAP_SAMPLE_SIZE) -> pd.DataFrame:
    """Random held-out loans."""
    df = pd.read_csv(TEST_PATH)
    return to_model_frame(df.sample(min(n, len(df)), random_state=42))


def _numeric_view(X: pd.DataFrame) -> pd.DataFrame:
    """SHAP plots colour by value; text categories have none, so show them grey."""
    view = X.copy()
    view[CATEGORICAL_FEATURES] = np.nan
    return view.astype("float64")


def plot_shap_summary(shap_values: pd.DataFrame, X: pd.DataFrame) -> None:
    shap.summary_plot(shap_values.to_numpy(), _numeric_view(X), max_display=20, show=False)
    plt.title("SHAP summary: effect on default risk")
    plt.savefig(os.path.join(FIG_DIR, "shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close("all")


def plot_shap_bar(shap_values: pd.DataFrame) -> None:
    top = shap_values.abs().mean().nlargest(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top.index, top.to_numpy(), color="#1565C0")
    ax.set(title="Top 20 features by mean |SHAP value|", xlabel="Mean |SHAP value|")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "shap_bar.png"), dpi=150)
    plt.close(fig)


def plot_shap_dependence(shap_values: pd.DataFrame, X: pd.DataFrame, top_n: int = 5) -> None:
    ranked = shap_values.abs().mean().sort_values(ascending=False).index
    for feature in [f for f in ranked if f not in CATEGORICAL_FEATURES][:top_n]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(X[feature], shap_values[feature], s=6, alpha=0.3, color="#1565C0")
        ax.axhline(0, color="k", lw=0.8)
        ax.set(title=f"SHAP dependence: {feature}", xlabel=feature,
               ylabel="SHAP value (higher = riskier)")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"shap_dependence_{feature}.png"), dpi=120)
        plt.close(fig)


def run_explainability():
    print("=" * 55)
    print("  Credit Risk — SHAP Explainability")
    print("=" * 55)
    model = load_model()
    X = load_sample_data()
    shap_values = compute_shap_values(build_explainer(model), model, X)

    importance = shap_values.abs().mean().sort_values(ascending=False)
    # Does risk rise or fall with the feature? Undefined for constant columns.
    direction = {
        f: float(X[f].corr(shap_values[f], method="spearman"))
        for f in importance.index
        if f not in CATEGORICAL_FEATURES
        and X[f].nunique() > 1 and shap_values[f].nunique() > 1
    }
    with open(DRIVERS_PATH, "w") as f:
        json.dump([{"feature": k, "mean_abs_shap": float(v), "direction": direction.get(k)}
                   for k, v in importance.items()], f, indent=2)
    print(importance.head(10).to_string())

    plot_shap_summary(shap_values, X)
    plot_shap_bar(shap_values)
    plot_shap_dependence(shap_values, X)
    print("\n✅  Explainability complete.")


if __name__ == "__main__":
    run_explainability()
