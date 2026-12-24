"""
dashboard/common.py
===================
Data and model loading shared by every page. All portfolio views use the held-out
test loans, which the model never saw during training.
"""

import json
import os
import sys

import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.expected_loss import build_portfolio_df
from src.predict import load_model
from src.train import MODELS_DIR, TEST_PATH

SETUP_HINT = (
    "📂 Trained model or data not found. Download the dataset "
    "(see `data/README.md`), then run `python run_pipeline.py`."
)


@st.cache_resource
def get_model(name: str = "best_model"):
    """A saved model, or None if the pipeline has not been run."""
    try:
        return load_model(name)
    except FileNotFoundError:
        return None


@st.cache_data
def get_evaluation() -> dict:
    path = os.path.join(MODELS_DIR, "evaluation_results.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


@st.cache_data(show_spinner="Scoring held-out loans …")
def _load_portfolio() -> pd.DataFrame:
    return build_portfolio_df(get_model(), pd.read_csv(TEST_PATH))


def get_portfolio() -> pd.DataFrame:
    """Scored test loans. Stops the page if the pipeline has not been run:
    placeholder numbers are never shown."""
    if get_model() is None or not os.path.exists(TEST_PATH):
        st.warning(SETUP_HINT)
        st.stop()
    return _load_portfolio().copy()
