"""
Tests on a small synthetic file, so they run without the 1.6 GB dataset.

    pytest
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from sklearn.pipeline import Pipeline

from src import data_preprocessing as dp
from src import expected_loss as el
from src.explainability import _source_feature, compute_shap_values
from src.feature_engineering import CATEGORICAL_FEATURES, FEATURES, add_bands, add_model_features
from src.predict import build_applicant, monthly_installment, predict_single
from src.train import build_classifiers, build_preprocessor, fit_classifier, split_data, to_model_frame

N = 4_000


@pytest.fixture(scope="module")
def raw_csv(tmp_path_factory):
    """Synthetic file in LendingClub's format, including post-origination columns."""
    rng = np.random.default_rng(0)
    rate = rng.uniform(6, 28, N).round(2)
    bad = rng.random(N) < (rate - 4) / 60
    df = pd.DataFrame({c: rng.integers(0, 50, N) for c in dp.RAW_NUMERIC})
    df["id"] = np.arange(N)
    df["loan_status"] = np.where(bad, "Charged Off", "Fully Paid")
    df["loan_amnt"] = rng.integers(20, 800, N) * 50
    df["annual_inc"] = rng.integers(20_000, 200_000, N)
    df["int_rate"] = rate
    df["term"] = rng.choice([" 36 months", " 60 months"], N)
    df["emp_length"] = rng.choice(["< 1 year", "1 year", "10+ years", None], N)
    df["fico_range_low"] = rng.integers(132, 168, N) * 5
    df["fico_range_high"] = df["fico_range_low"] + 4
    df["home_ownership"] = rng.choice(["RENT", "OWN", "MORTGAGE", "ANY"], N)
    df["verification_status"] = rng.choice(["Verified", "Not Verified"], N)
    df["purpose"] = rng.choice(["car", "credit_card", "other"], N)
    df["application_type"] = "Individual"
    df["issue_d"] = rng.choice(["Jan-2013", "Jun-2015"], N)
    df["earliest_cr_line"] = "Jan-2000"
    df["debt_settlement_flag"] = np.where(bad, "Y", "N")
    df["recoveries"] = np.where(bad, 500, 0)
    df.loc[0, "loan_status"] = "Current"
    df = pd.concat([df, df.iloc[[5]]])          # a duplicated loan
    path = tmp_path_factory.mktemp("data") / "loan.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture(scope="module")
def clean(raw_csv, tmp_path_factory):
    out = tmp_path_factory.mktemp("out") / "clean.csv"
    dp.run_preprocessing(raw_path=raw_csv, out_path=str(out))
    return add_model_features(pd.read_csv(out))


@pytest.fixture(scope="module")
def models(clean):
    parts = split_data(to_model_frame(clean), clean["default"])
    X_train, X_val, _, y_train, y_val, _ = parts
    prep = build_preprocessor().fit(X_train)
    fitted = {}
    for name, clf in build_classifiers().items():
        fit_classifier(clf, prep.transform(X_train).astype("float32"), y_train,
                       prep.transform(X_val).astype("float32"), y_val)
        fitted[name] = Pipeline([("prep", prep), ("clf", clf)])
    return fitted, parts


def test_no_post_origination_columns(clean):
    assert not set(FEATURES) & set(dp.POST_ORIGINATION_COLS)
    assert not set(clean.columns) & set(dp.POST_ORIGINATION_COLS)
    assert not {"default", "issue_year", "id"} & set(FEATURES)


def test_parsing(clean):
    assert len(clean) == N - 1                  # one unfinished loan, one duplicate removed
    assert set(clean["term"]) == {36, 60}
    assert set(clean["emp_length"].dropna()) == {0, 1, 10}
    assert clean["emp_length"].isna().any()     # missing stays missing
    assert "ANY" not in set(clean["home_ownership"])


def test_splits_do_not_overlap(models):
    X_train, X_val, X_test = models[1][:3]
    a, b, c = set(X_train.index), set(X_val.index), set(X_test.index)
    assert not (a & b or a & c or b & c)


def test_preprocessing_is_fitted_on_train_only(models):
    fitted, (X_train, *_) = models
    numeric = fitted["XGBoost"].named_steps["prep"].named_transformers_["num"]
    cap = numeric.named_steps["cap"].caps_["annual_inc"]
    assert cap == pytest.approx(X_train["annual_inc"].quantile(0.99))


def test_probabilities_are_calibrated_on_average(models):
    fitted, (_, _, X_test, _, _, y_test) = models
    for name, model in fitted.items():
        assert abs(model.predict_proba(X_test)[:, 1].mean() - y_test.mean()) < 0.05, name


def test_missing_fields_are_imputed_not_zero():
    X = build_applicant(loan_amnt=10_000, annual_inc=60_000, dti=15, int_rate=10, fico=720)
    assert X["fico_avg"].iloc[0] == 720
    assert np.isnan(X["tot_cur_bal"].iloc[0])
    # Not asked is different from "applicant stated no employment"
    assert np.isnan(X["emp_length_missing"].iloc[0])
    stated_none = build_applicant(loan_amnt=10_000, annual_inc=60_000, dti=15, int_rate=10,
                                  fico=720, emp_length=np.nan)
    assert stated_none["emp_length_missing"].iloc[0] == 1
    with pytest.raises(ValueError):
        build_applicant(loan_amnt=1, annual_inc=1, dti=1, int_rate=1, fico=700, typo=1)


def test_scoring_and_risk_direction(models):
    base = dict(loan_amnt=10_000, annual_inc=60_000, dti=15, fico=720)
    for model in models[0].values():
        low = predict_single(model, int_rate=7, **base)["pd_prob"]
        high = predict_single(model, int_rate=26, **base)["pd_prob"]
        assert 0 <= low < high <= 1


def test_shap_covers_every_feature(models):
    import shap
    model, X = models[0]["XGBoost"], models[1][2].head(5)
    values = compute_shap_values(shap.TreeExplainer(model.named_steps["clf"]), model, X)
    assert list(values.columns) == FEATURES and values.notna().all().all()
    assert _source_feature("home_ownership_RENT") == "home_ownership"
    assert set(CATEGORICAL_FEATURES) <= set(values.columns)


def test_expected_loss():
    assert el.compute_expected_loss(0.2, 10_000, 0.9) == pytest.approx(0.2 * 0.9 * 7_200)
    assert [el.assign_risk_segment(p) for p in (0.149, 0.15, 0.349, 0.35)] == [
        "Low", "Medium", "Medium", "High"]
    assert monthly_installment(12_000, 0, 36) == pytest.approx(333.33, abs=0.01)


def test_fico_bands():
    df = pd.DataFrame({"fico_avg": [667, 672, 847.5], "dti": [10, 20, 40], "annual_inc": [1, 1, 1]})
    assert [b.split(" (")[0] for b in add_bands(df)["fico_band"]] == ["Fair", "Good", "Exceptional"]
