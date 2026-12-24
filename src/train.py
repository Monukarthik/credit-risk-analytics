"""
src/train.py
============
Phase 3 - Model training and evaluation.

Split: 70% train / 15% validation / 15% test, stratified by outcome.
  train       fits everything: outlier caps, imputation, encoding, scaling, model
  validation  chooses XGBoost's tree count, the best model and the F1 threshold
  test        used only for the reported numbers, never for a choice

Models are trained WITHOUT class re-weighting. Re-weighting barely changes the
ranking of borrowers but inflates predicted probabilities, and Expected Loss
needs probabilities that match real default rates.

An out-of-time check also trains on older loans and tests on newer ones, which is
closer to real use than a random split.

Usage:
    python src/train.py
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
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    precision_recall_curve, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.feature_engineering import (
    CATEGORICAL_FEATURES, FEATURES, FEATURES_PATH, NUMERIC_FEATURES,
)
from src.preprocessor import OutlierCapper

MODELS_DIR = os.path.join(BASE_DIR, "models")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
TEST_PATH = os.path.join(BASE_DIR, "data", "loan_test.csv")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

RANDOM_STATE = 42

# Out-of-time check: 36-month loans issued up to 2015 had all reached maturity
# when the data ends (2018 Q4), so their outcomes are complete.
OOT_TRAIN_YEARS = (2007, 2014)
OOT_TEST_YEAR = 2015


# ─────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────

def to_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Select model inputs with consistent types. Absent columns become missing."""
    X = df.reindex(columns=FEATURES)
    X[NUMERIC_FEATURES] = X[NUMERIC_FEATURES].astype("float32")
    for col in CATEGORICAL_FEATURES:
        values = X[col].astype(object)
        X[col] = values.where(values.notna(), np.nan)
    return X


def load_data(path: str = FEATURES_PATH):
    """Return X, y and the issue year (used only for the out-of-time check)."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} loans, {len(FEATURES)} features, "
          f"default rate {df['default'].mean():.2%}")
    return to_model_frame(df), df["default"], df["issue_year"]


def split_data(X, y):
    """70 / 15 / 15 stratified split."""
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────

def build_preprocessor() -> ColumnTransformer:
    """Cap outliers, impute, scale and one-hot encode. Fitted on train only."""
    numeric = Pipeline([
        ("cap", OutlierCapper()),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                 dtype=np.float32)),
    ])
    return ColumnTransformer(
        [("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)],
        verbose_feature_names_out=False,
    )


def build_classifiers() -> dict:
    return {
        "Logistic Regression": LogisticRegression(C=0.1, max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=200, random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=50, max_samples=0.25,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=1500, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=50, reg_lambda=5.0,
            eval_metric="logloss", early_stopping_rounds=50,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }


def fit_classifier(clf, X_train, y_train, X_val, y_val):
    """Fit; XGBoost stops adding trees once validation loss stops improving."""
    if isinstance(clf, XGBClassifier):
        clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    else:
        clf.fit(X_train, y_train)
    return clf


# ─────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────

def find_best_threshold(y_val, p_val) -> float:
    """Threshold with the highest F1 on the VALIDATION set."""
    thresholds = np.arange(0.05, 0.80, 0.01)
    scores = [f1_score(y_val, p_val >= t, zero_division=0) for t in thresholds]
    return float(round(thresholds[int(np.argmax(scores))], 2))


def evaluate(name, p_train, y_train, p_val, y_val, p_test, y_test) -> dict:
    threshold = find_best_threshold(y_val, p_val)
    pred = p_test >= threshold
    train_auc = roc_auc_score(y_train, p_train)
    test_auc = roc_auc_score(y_test, p_test)
    result = {
        "model": name,
        "roc_auc_train": train_auc,
        "roc_auc_val": roc_auc_score(y_val, p_val),
        "roc_auc": test_auc,
        "overfit_gap": train_auc - test_auc,
        "pr_auc": average_precision_score(y_test, p_test),
        "f1_opt": f1_score(y_test, pred, zero_division=0),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "brier": brier_score_loss(y_test, p_test),
        "mean_predicted_pd": float(np.mean(p_test)),
        "actual_default_rate": float(np.mean(y_test)),
        "opt_threshold": threshold,
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }
    print(f"    ROC-AUC train {train_auc:.4f} | val {result['roc_auc_val']:.4f} "
          f"| test {test_auc:.4f}   mean PD {result['mean_predicted_pd']:.2%} "
          f"vs actual {result['actual_default_rate']:.2%}")
    return result


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Predicted vs actual default rate in equal-sized groups of rising PD."""
    group = pd.qcut(p, bins, labels=False, duplicates="drop")
    table = pd.DataFrame({"g": group, "predicted": p, "actual": np.asarray(y)})
    return table.groupby("g").mean()


def out_of_time_check(clf, X, y, issue_year) -> dict:
    """Train on loans issued up to 2014, test on loans issued in 2015."""
    past = issue_year.between(*OOT_TRAIN_YEARS) & (X["term"] == 36)
    future = (issue_year == OOT_TEST_YEAR) & (X["term"] == 36)
    if min(past.sum(), future.sum()) < 1000 or y[future].nunique() < 2:
        print("    Skipped: not enough loans in the date ranges")
        return {}
    X_fit, X_stop, y_fit, y_stop = train_test_split(
        X[past], y[past], test_size=0.15, stratify=y[past], random_state=RANDOM_STATE
    )
    prep = build_preprocessor()
    A_fit = prep.fit_transform(X_fit)
    clf = fit_classifier(clone(clf), A_fit, y_fit, prep.transform(X_stop), y_stop)
    p = clf.predict_proba(prep.transform(X[future]))[:, 1]
    result = {
        "train_period": f"{OOT_TRAIN_YEARS[0]}-{OOT_TRAIN_YEARS[1]}",
        "test_period": str(OOT_TEST_YEAR),
        "n_train": int(past.sum()), "n_test": int(future.sum()),
        "roc_auc": roc_auc_score(y[future], p),
        "mean_predicted_pd": float(p.mean()),
        "actual_default_rate": float(y[future].mean()),
    }
    print(f"    ROC-AUC {result['roc_auc']:.4f}   mean PD "
          f"{result['mean_predicted_pd']:.2%} vs actual "
          f"{result['actual_default_rate']:.2%}")
    return result


# ─────────────────────────────────────────────
# Charts
# ─────────────────────────────────────────────

COLORS = ["#1565C0", "#E65100", "#2E7D32", "#6A1B9A"]


def plot_curves(probs: dict, y_test) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for (name, p), color in zip(probs.items(), COLORS):
        fpr, tpr, _ = roc_curve(y_test, p)
        axes[0].plot(fpr, tpr, color=color, label=f"{name} ({roc_auc_score(y_test, p):.3f})")
        prec, rec, _ = precision_recall_curve(y_test, p)
        axes[1].plot(rec, prec, color=color,
                     label=f"{name} ({average_precision_score(y_test, p):.3f})")
        cal = calibration_table(y_test, p)
        axes[2].plot(cal["predicted"], cal["actual"], "o-", color=color, label=name)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set(title="ROC curve (test set)", xlabel="False positive rate",
                ylabel="True positive rate")
    axes[1].axhline(np.mean(y_test), color="k", ls="--", alpha=0.5)
    axes[1].set(title="Precision-recall curve (test set)", xlabel="Recall",
                ylabel="Precision")
    top = max(axes[2].get_xlim()[1], axes[2].get_ylim()[1])
    axes[2].plot([0, top], [0, top], "k--", alpha=0.5)
    axes[2].set(title="Calibration (test set)", xlabel="Predicted default probability",
                ylabel="Actual default rate")
    for ax in axes:
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "roc_pr_curves.png"), dpi=150)
    plt.close(fig)


def plot_confusion_matrices(results: list) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    for ax, res in zip(np.atleast_1d(axes), results):
        sns.heatmap(np.array(res["confusion_matrix"]), annot=True, fmt=",d", ax=ax,
                    cmap="Blues", cbar=False,
                    xticklabels=["Predicted 0", "Predicted 1"],
                    yticklabels=["Actual 0", "Actual 1"])
        ax.set_title(f"{res['model']} (threshold {res['opt_threshold']:.2f})")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "confusion_matrices.png"), dpi=150)
    plt.close(fig)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def run_training():
    """Train, evaluate and save. Returns (models, results, X_test, y_test)."""
    print("=" * 55)
    print("  Credit Risk — Model Training & Evaluation")
    print("=" * 55)

    X, y, issue_year = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print(f"Split: train {len(X_train):,} | val {len(X_val):,} | test {len(X_test):,}")

    prep = build_preprocessor()
    A_train = prep.fit_transform(X_train).astype("float32")
    A_val = prep.transform(X_val).astype("float32")
    A_test = prep.transform(X_test).astype("float32")

    models, results, test_probs = {}, [], {}
    for name, clf in build_classifiers().items():
        print(f"\n  → {name}")
        fit_classifier(clf, A_train, y_train, A_val, y_val)
        p_train, p_val, p_test = (
            clf.predict_proba(A)[:, 1] for A in (A_train, A_val, A_test)
        )
        results.append(evaluate(name, p_train, y_train, p_val, y_val, p_test, y_test))
        test_probs[name] = p_test
        # One object holds preprocessing + model, so scoring always matches training
        models[name] = Pipeline([("prep", prep), ("clf", clf)])
        joblib.dump(models[name],
                    os.path.join(MODELS_DIR, f"{name.lower().replace(' ', '_')}.joblib"),
                    compress=3)

    # Chosen on validation, never on test
    best = max(results, key=lambda r: r["roc_auc_val"])["model"]
    print(f"\n🏆  Best model on validation: {best}")
    joblib.dump(models[best], os.path.join(MODELS_DIR, "best_model.joblib"), compress=3)
    joblib.dump(X_train.sample(min(500, len(X_train)), random_state=RANDOM_STATE),
                os.path.join(MODELS_DIR, "shap_background.joblib"))

    print("\n  → Out-of-time check")
    del A_train, A_val, A_test
    oot = out_of_time_check(build_classifiers()[best], X, y, issue_year)

    summary = {
        "best_model": best,
        "n_loans": len(X), "n_features": len(FEATURES),
        "n_train": len(X_train), "n_val": len(X_val), "n_test": len(X_test),
        "default_rate": float(y.mean()),
        # Reference point: ranking borrowers by LendingClub's interest rate alone
        "baseline_int_rate_auc": roc_auc_score(y_test, X_test["int_rate"]),
        "results": results,
        "out_of_time": oot,
        "calibration": calibration_table(y_test, test_probs[best]).to_dict("list"),
    }
    with open(os.path.join(MODELS_DIR, "evaluation_results.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Held-out loans: Expected Loss and the dashboard only use loans the model
    # has never seen
    X_test.assign(default=y_test).to_csv(TEST_PATH, index=False)

    plot_curves(test_probs, y_test)
    plot_confusion_matrices(results)
    print("\n✅  Training complete.")
    return models, results, X_test, y_test


if __name__ == "__main__":
    run_training()
