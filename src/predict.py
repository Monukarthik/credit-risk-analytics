"""
src/predict.py
==============
Inference API — used by the Streamlit dashboard and notebooks
to make predictions from the saved best model.

Usage (standalone):
    python src/predict.py

Usage (imported):
    from src.predict import load_model_artifacts, predict_single
"""

import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")


# ─────────────────────────────────────────────
# Model loading (cached in dashboard)
# ─────────────────────────────────────────────

def load_model_artifacts() -> tuple:
    """
    Load the best trained model and feature list.

    Returns
    -------
    (model, feature_names)
    """
    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    feature_path = os.path.join(MODELS_DIR, "feature_names.json")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Run src/train.py first."
        )

    model = joblib.load(model_path)
    with open(feature_path) as f:
        feature_names = json.load(f)

    return model, feature_names


# ─────────────────────────────────────────────
# Prediction helpers
# ─────────────────────────────────────────────

def predict_proba_batch(model, X: pd.DataFrame) -> np.ndarray:
    """Return PD (probability of default) for a batch of loans."""
    return model.predict_proba(X)[:, 1]


def predict_single(
    model,
    feature_names: list,
    loan_amnt: float,
    annual_inc: float,
    dti: float,
    int_rate: float,
    fico_low: float,
    term: float = 36,
    revol_util: float = 50.0,
    delinq_2yrs: float = 0,
    open_acc: float = 10,
    pub_rec: float = 0,
    inq_last_6mths: float = 0,
    **extra_features,
) -> dict:
    """
    Predict PD for a single borrower.

    Returns a dict with:
      - pd_prob       : float (0–1)
      - risk_segment  : str ("Low" / "Medium" / "High")
      - decision      : str ("Approve" / "Review" / "Reject")
      - input_df      : pd.DataFrame (for SHAP)
    """
    # Build a single-row dataframe with all expected features, defaulting to 0
    row = dict.fromkeys(feature_names, 0.0)

    # Fill known inputs
    row.update({
        "loan_amnt": loan_amnt,
        "funded_amnt": loan_amnt,
        "annual_inc": annual_inc,
        "dti": dti,
        "int_rate": int_rate,
        "fico_range_low": fico_low,
        "fico_avg": fico_low + 5,  # midpoint approximation
        "term": term,
        "revol_util": revol_util,
        "delinq_2yrs": delinq_2yrs,
        "open_acc": open_acc,
        "pub_rec": pub_rec,
        "inq_last_6mths": inq_last_6mths,
        "loan_to_income": loan_amnt / max(annual_inc, 1),
        "installment": (loan_amnt * (int_rate / 1200)) / (
            1 - (1 + int_rate / 1200) ** -term
        ) if int_rate > 0 else loan_amnt / term,
    })

    # Override with any extra features provided
    for k, v in extra_features.items():
        if k in row:
            row[k] = v

    input_df = pd.DataFrame([row])[feature_names]
    pd_prob = float(model.predict_proba(input_df)[0, 1])

    # Risk segmentation
    if pd_prob < 0.15:
        risk_segment = "Low"
        decision = "✅ Approve"
    elif pd_prob < 0.35:
        risk_segment = "Medium"
        decision = "🔍 Review"
    else:
        risk_segment = "High"
        decision = "❌ Reject"

    return {
        "pd_prob": pd_prob,
        "risk_segment": risk_segment,
        "decision": decision,
        "input_df": input_df,
    }


# ─────────────────────────────────────────────
# Portfolio-level predictions
# ─────────────────────────────────────────────

def add_predictions_to_portfolio(
    model, feature_names: list, df: pd.DataFrame
) -> pd.DataFrame:
    """
    Add PD predictions and risk segment labels to a portfolio DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns matching feature_names (or a subset).

    Returns
    -------
    pd.DataFrame with added columns: pd_prob, risk_segment
    """
    # Align columns: fill missing with 0, drop extras
    X = pd.DataFrame(0.0, index=df.index, columns=feature_names)
    common = [c for c in feature_names if c in df.columns]
    X[common] = df[common].values if len(common) > 0 else X[common]

    df = df.copy()
    df["pd_prob"] = model.predict_proba(X)[:, 1]
    df["risk_segment"] = pd.cut(
        df["pd_prob"],
        bins=[-np.inf, 0.15, 0.35, np.inf],
        labels=["Low", "Medium", "High"],
    )
    return df


# ─────────────────────────────────────────────
# CLI demo
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading model …")
    model, feature_names = load_model_artifacts()
    print(f"Model loaded. Features: {len(feature_names)}")

    # Example prediction — low-risk borrower
    result = predict_single(
        model=model,
        feature_names=feature_names,
        loan_amnt=10_000,
        annual_inc=80_000,
        dti=12.5,
        int_rate=7.5,
        fico_low=740,
        term=36,
        revol_util=20.0,
        delinq_2yrs=0,
    )
    print(f"\n--- Example: Low-Risk Borrower ---")
    print(f"PD Probability : {result['pd_prob']:.2%}")
    print(f"Risk Segment   : {result['risk_segment']}")
    print(f"Decision       : {result['decision']}")

    # Example — high-risk borrower
    result2 = predict_single(
        model=model,
        feature_names=feature_names,
        loan_amnt=30_000,
        annual_inc=35_000,
        dti=38.0,
        int_rate=22.5,
        fico_low=580,
        term=60,
        revol_util=88.0,
        delinq_2yrs=3,
        pub_rec=2,
    )
    print(f"\n--- Example: High-Risk Borrower ---")
    print(f"PD Probability : {result2['pd_prob']:.2%}")
    print(f"Risk Segment   : {result2['risk_segment']}")
    print(f"Decision       : {result2['decision']}")
