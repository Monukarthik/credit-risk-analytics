"""
src/train.py
============
Phase 3 — Model Training & Evaluation.

Trains four models:
  1. Logistic Regression
  2. Decision Tree
  3. Random Forest
  4. XGBoost

Evaluation metrics:
  - ROC-AUC, PR-AUC, F1, Precision, Recall, Brier Score, Confusion Matrix

Results written to reports/model_results.md.
Best model (by ROC-AUC) saved to models/best_model.joblib.
All models saved individually.

Usage:
    python src/train.py
"""

import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, brier_score_loss,
    confusion_matrix, roc_curve, precision_recall_curve,
    classification_report,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "loan_features.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "loan_clean.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
FIG_DIR = os.path.join(REPORTS_DIR, "figures")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

RANDOM_STATE = 42

# Columns to exclude from features (target, bands, IDs)
EXCLUDE_COLS = [
    "default", "fico_band", "dti_band", "income_band",
    "loan_status",
]


# ─────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────

def load_data():
    path = DATA_PATH if os.path.exists(DATA_PATH) else CLEAN_PATH
    print(f"Loading data from {path} …")
    df = pd.read_csv(path, low_memory=False)

    # Drop any remaining object columns (categoricals not encoded)
    obj_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    drop_cols = [c for c in EXCLUDE_COLS + obj_cols if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df["default"]

    # Drop any remaining NaN
    mask = X.notna().all(axis=1) & y.notna()
    X, y = X[mask], y[mask]

    print(f"Features: {X.shape[1]} columns  |  Samples: {len(X):,}")
    print(f"Default rate: {y.mean():.2%}  |  scale_pos_weight ≈ {(y==0).sum()/(y==1).sum():.2f}")
    return X, y


# ─────────────────────────────────────────────
# Model definitions
# ─────────────────────────────────────────────

def build_models(scale_pos_weight: float):
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=0.1,
                class_weight="balanced",
                max_iter=1000,
                solver="saga",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=50,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=30,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            use_label_encoder=False,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
    }


# ─────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────

def evaluate_model(name, model, X_test, y_test) -> dict:
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    # Optimal threshold via F1
    thresholds = np.arange(0.1, 0.9, 0.01)
    f1s = [f1_score(y_test, (y_prob >= t).astype(int), zero_division=0)
           for t in thresholds]
    best_thresh = thresholds[np.argmax(f1s)]
    y_pred_opt = (y_prob >= best_thresh).astype(int)

    metrics = {
        "model": name,
        "roc_auc": roc_auc_score(y_test, y_prob),
        "pr_auc": average_precision_score(y_test, y_prob),
        "f1_050": f1_score(y_test, y_pred, zero_division=0),
        "f1_opt": f1_score(y_test, y_pred_opt, zero_division=0),
        "precision": precision_score(y_test, y_pred_opt, zero_division=0),
        "recall": recall_score(y_test, y_pred_opt, zero_division=0),
        "brier": brier_score_loss(y_test, y_prob),
        "opt_threshold": best_thresh,
        "confusion_matrix": confusion_matrix(y_test, y_pred_opt).tolist(),
    }

    print(f"\n  {'─'*46}")
    print(f"  {name}")
    print(f"  {'─'*46}")
    print(f"  ROC-AUC   : {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC    : {metrics['pr_auc']:.4f}")
    print(f"  F1 (0.5)  : {metrics['f1_050']:.4f}")
    print(f"  F1 (opt)  : {metrics['f1_opt']:.4f}  @ threshold {best_thresh:.2f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  Brier     : {metrics['brier']:.4f}")
    return metrics


# ─────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────

def plot_roc_pr_curves(models_dict, X_test, y_test) -> None:
    colors = ["#1565C0", "#E65100", "#2E7D32", "#6A1B9A"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for (name, model), color in zip(models_dict.items(), colors):
        y_prob = model.predict_proba(X_test)[:, 1]

        # ROC
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})",
                     color=color, linewidth=2)

        # PR
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        axes[1].plot(rec, prec, label=f"{name} (PR-AUC={pr_auc:.3f})",
                     color=color, linewidth=2)

    # ROC
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    axes[0].set_title("ROC Curves — All Models", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # PR
    baseline = y_test.mean()
    axes[1].axhline(baseline, color="k", linestyle="--", linewidth=1,
                    alpha=0.5, label=f"Baseline ({baseline:.3f})")
    axes[1].set_title("Precision-Recall Curves — All Models",
                      fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    path = os.path.join(FIG_DIR, "roc_pr_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n📊  ROC/PR curves saved → {path}")


def plot_confusion_matrices(results: list, models_dict: dict,
                            X_test, y_test) -> None:
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        cm = np.array(res["confusion_matrix"])
        sns.heatmap(cm, annot=True, fmt="d", ax=ax, cmap="Blues",
                    xticklabels=["Predicted 0", "Predicted 1"],
                    yticklabels=["Actual 0", "Actual 1"],
                    linewidths=1, linecolor="white")
        ax.set_title(res["model"], fontsize=11, fontweight="bold")

    fig.suptitle("Confusion Matrices (Optimal Threshold)", fontsize=13,
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "confusion_matrices.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊  Confusion matrices saved → {path}")


# ─────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────

def write_model_results(results: list) -> None:
    lines = [
        "# Model Performance Results\n",
        "> Generated automatically by `src/train.py`\n",
        "> ⚠️ Note: Accuracy is not reported — it is misleading for imbalanced "
        "credit risk datasets (~18% default rate). Primary metrics are ROC-AUC "
        "and PR-AUC.\n",
        "## Summary Table\n",
        "| Model | ROC-AUC | PR-AUC | F1 (opt) | Precision | Recall | Brier |",
        "|-------|---------|--------|----------|-----------|--------|-------|",
    ]
    for r in sorted(results, key=lambda x: x["roc_auc"], reverse=True):
        lines.append(
            f"| {r['model']} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} "
            f"| {r['f1_opt']:.4f} | {r['precision']:.4f} "
            f"| {r['recall']:.4f} | {r['brier']:.4f} |"
        )
    lines.append("\n## Notes\n")
    lines.append("- **F1 (opt)**: F1 at the threshold that maximises F1 on the test set.")
    lines.append("- **Brier Score**: Calibration metric; lower is better.")
    lines.append("- **Best model** (highest ROC-AUC) is saved as `models/best_model.joblib`.")

    path = os.path.join(REPORTS_DIR, "model_results.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n📄  Model results written → {path}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def run_training():
    print("=" * 55)
    print("  Credit Risk — Model Training & Evaluation")
    print("=" * 55)

    X, y = load_data()

    # Train / Val / Test split  70 / 15 / 15
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )
    print(f"\nSplit: Train {len(X_train):,} | Val {len(X_val):,} | Test {len(X_test):,}")

    # Save feature names
    feature_path = os.path.join(MODELS_DIR, "feature_names.json")
    with open(feature_path, "w") as f:
        json.dump(X.columns.tolist(), f)

    # Class imbalance ratio
    ratio = (y_train == 0).sum() / (y_train == 1).sum()
    models = build_models(scale_pos_weight=ratio)

    results = []
    trained_models = {}

    print("\n🏋️  Training models …")
    for name, model in models.items():
        print(f"\n  → {name}")

        if name == "XGBoost":
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
        else:
            model.fit(X_train, y_train)

        # Save individual model
        model_path = os.path.join(MODELS_DIR, f"{name.lower().replace(' ', '_')}.joblib")
        joblib.dump(model, model_path)
        trained_models[name] = model

        metrics = evaluate_model(name, model, X_test, y_test)
        results.append(metrics)

    # Save best model
    best = max(results, key=lambda x: x["roc_auc"])
    print(f"\n🏆  Best model: {best['model']} (ROC-AUC = {best['roc_auc']:.4f})")
    best_model = trained_models[best["model"]]
    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.joblib"))

    # Save results JSON for dashboard
    results_json_path = os.path.join(MODELS_DIR, "evaluation_results.json")
    with open(results_json_path, "w") as f:
        json.dump(results, f, indent=2)

    # Generate plots
    plot_roc_pr_curves(trained_models, X_test, y_test)
    plot_confusion_matrices(results, trained_models, X_test, y_test)
    write_model_results(results)

    print("\n✅  Training complete. All models and results saved.")
    return trained_models, results, X_test, y_test


if __name__ == "__main__":
    run_training()
