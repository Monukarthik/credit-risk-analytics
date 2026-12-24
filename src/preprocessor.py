"""
src/preprocessor.py
===================
Outlier capping as a scikit-learn step, so the caps are learned from training
data only. It has its own module so saved models load from any script.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# Skewed amounts capped at the 99th percentile. Count-type columns are left alone
# because their 99th percentile can be 0, which would erase the feature.
CAPPED_COLUMNS = [
    "annual_inc", "dti", "revol_bal", "revol_util", "total_acc", "open_acc",
    "avg_cur_bal", "bc_open_to_buy", "bc_util", "tot_cur_bal",
    "tot_hi_cred_lim", "total_bc_limit", "loan_to_income",
]


class OutlierCapper(TransformerMixin, BaseEstimator):
    """Cap CAPPED_COLUMNS at a quantile learned during fit."""

    def __init__(self, quantile: float = 0.99):
        self.quantile = quantile

    def fit(self, X, y=None):
        columns = [c for c in CAPPED_COLUMNS if c in X.columns]
        self.caps_ = X[columns].quantile(self.quantile).dropna().to_dict()
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = X.copy()
        for col, cap in self.caps_.items():
            X[col] = X[col].clip(upper=cap)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_
