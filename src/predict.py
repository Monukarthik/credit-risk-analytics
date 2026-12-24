"""
src/predict.py
==============
Scoring API used by the pipeline and the dashboard.

Fields you do not supply are treated as MISSING and filled by the imputer learned
in training. They are never set to 0, which would describe an impossible borrower.

Usage:
    python src/predict.py
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.expected_loss import assign_risk_segment, recommendation
from src.feature_engineering import add_model_features
from src.train import to_model_frame

MODELS_DIR = os.path.join(BASE_DIR, "models")


def load_model(name: str = "best_model"):
    """Load a saved pipeline (preprocessing + classifier)."""
    path = os.path.join(MODELS_DIR, f"{name}.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at {path}. Run `python run_pipeline.py`.")
    return joblib.load(path)


def predict_pd(model, df: pd.DataFrame) -> np.ndarray:
    """Probability of default for each row."""
    return model.predict_proba(to_model_frame(df))[:, 1]


def monthly_installment(loan_amnt: float, int_rate: float, term: int) -> float:
    """Standard amortising payment."""
    r = int_rate / 1200
    return loan_amnt / term if r == 0 else loan_amnt * r / (1 - (1 + r) ** -term)


def build_applicant(*, loan_amnt, annual_inc, dti, int_rate, fico, term=36,
                    **other_features) -> pd.DataFrame:
    """One-row frame for a single applicant. `other_features` are optional."""
    unknown = set(other_features) - set(to_model_frame(pd.DataFrame()).columns)
    if unknown:
        raise ValueError(f"Unknown features: {sorted(unknown)}")
    row = {
        "loan_amnt": loan_amnt, "annual_inc": annual_inc, "dti": dti,
        "int_rate": int_rate, "fico_avg": fico, "term": term,
        "installment": monthly_installment(loan_amnt, int_rate, term),
        **other_features,
    }
    return to_model_frame(add_model_features(pd.DataFrame([row])))


def predict_single(model, **applicant) -> dict:
    """Score one applicant. See build_applicant() for the arguments."""
    X = build_applicant(**applicant)
    pd_prob = float(model.predict_proba(X)[0, 1])
    return {
        "pd_prob": pd_prob,
        "risk_segment": assign_risk_segment(pd_prob),
        "decision": recommendation(pd_prob),
        "input_df": X,
    }


if __name__ == "__main__":
    model = load_model()
    examples = {
        "Stronger applicant": dict(loan_amnt=10_000, annual_inc=80_000, dti=12.5,
                                   int_rate=7.5, fico=760, term=36, revol_util=20),
        "Weaker applicant": dict(loan_amnt=30_000, annual_inc=40_000, dti=35,
                                 int_rate=22.5, fico=665, term=60, revol_util=88),
    }
    for label, applicant in examples.items():
        r = predict_single(model, **applicant)
        print(f"{label}: PD {r['pd_prob']:.1%} | {r['risk_segment']} | {r['decision']}")
