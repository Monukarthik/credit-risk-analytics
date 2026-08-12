"""
src/data_preprocessing.py
==========================
Phase 1 — Data Preparation for the Credit Risk Analytics Platform.

Steps performed:
  1. Load raw LendingClub CSV
  2. Filter to completed loans (Fully Paid / Charged Off / Default)
  3. Create binary target: default = 1, non-default = 0
  4. Drop post-origination columns
  5. Missing-value analysis and imputation
  6. Outlier detection and capping (99th percentile)
  7. Duplicate detection and removal
  8. Categorical encoding
  9. Class imbalance analysis
  10. Save cleaned dataset to data/loan_clean.csv

Usage:
    python src/data_preprocessing.py
"""

import os
import warnings
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "loan.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "loan_clean.csv")

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

# Columns that are post-origination — not used by the PD model
POST_ORIGINATION_COLS = [
    "recoveries", "collection_recovery_fee",
    "total_pymnt", "total_pymnt_inv",
    "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
    "out_prncp", "out_prncp_inv",
    "last_pymnt_d", "last_pymnt_amnt",
    "next_pymnt_d",
    "last_credit_pull_d",
    # Last FICO is post-origination (updated after loan issued)
    "last_fico_range_low", "last_fico_range_high",
    # Admin/ID columns
    "id", "member_id", "url", "desc",
    # Redundant with funded_amnt
    "funded_amnt_inv",
]

# Loan status values that represent completed loans (known outcome)
COMPLETED_STATUSES = [
    "Fully Paid",
    "Charged Off",
    "Default",
    "Does not meet the credit policy. Status:Charged Off",
    "Does not meet the credit policy. Status:Fully Paid",
]

# Bad (default) status values → target = 1
BAD_STATUSES = [
    "Charged Off",
    "Default",
    "Does not meet the credit policy. Status:Charged Off",
]

# Categorical columns to encode
CATEGORICAL_COLS = [
    "term", "grade", "sub_grade", "emp_length",
    "home_ownership", "verification_status", "purpose",
    "addr_state", "initial_list_status", "application_type",
]

# Numeric columns susceptible to outliers
OUTLIER_COLS = [
    "annual_inc", "loan_amnt", "funded_amnt", "dti",
    "revol_bal", "total_acc", "open_acc", "installment",
]


# ─────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────

def load_raw(path: str, nrows: int = None) -> pd.DataFrame:
    """Load raw LendingClub CSV. Use nrows for quick testing."""
    print(f"[1/9] Loading raw data from {path} …")
    df = pd.read_csv(path, low_memory=False, nrows=nrows)
    print(f"      Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def filter_completed_loans(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only loans with a known final outcome."""
    print("[2/9] Filtering to completed loans …")
    before = len(df)
    df = df[df["loan_status"].isin(COMPLETED_STATUSES)].copy()
    after = len(df)
    print(f"      Removed {before - after:,} in-progress loans "
          f"({(before - after) / before:.1%})")
    print(f"      Remaining: {after:,} rows")
    return df


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """Create binary target: 1 = default/bad, 0 = fully paid/good."""
    print("[3/9] Creating binary target variable …")
    df["default"] = df["loan_status"].isin(BAD_STATUSES).astype(int)
    counts = df["default"].value_counts()
    default_rate = counts[1] / len(df)
    imbalance_ratio = counts[0] / counts[1]
    print(f"      Non-default (0): {counts[0]:,} ({1 - default_rate:.1%})")
    print(f"      Default     (1): {counts[1]:,} ({default_rate:.1%})")
    print(f"      Imbalance ratio: {imbalance_ratio:.2f}:1")
    print(f"      Recommended scale_pos_weight for XGBoost: {imbalance_ratio:.2f}")
    return df


def drop_post_origination_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop post-origination and ID columns."""
    print("[4/9] Dropping post-origination / irrelevant columns …")
    cols_to_drop = [c for c in POST_ORIGINATION_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop + ["loan_status"])
    print(f"      Dropped {len(cols_to_drop)} post-origination columns")
    return df


def analyse_missing(df: pd.DataFrame, threshold: float = 0.40) -> pd.DataFrame:
    """
    - Drop columns with > threshold missing values.
    - Fill remaining numeric nulls with median.
    - Fill remaining categorical nulls with 'Unknown'.
    """
    print(f"[5/9] Missing-value analysis (drop threshold: {threshold:.0%}) …")
    missing_frac = df.isnull().mean()
    high_missing = missing_frac[missing_frac > threshold].index.tolist()
    print(f"      Columns dropped (>{threshold:.0%} missing): {len(high_missing)}")
    if high_missing:
        print(f"      → {high_missing[:10]} {'...' if len(high_missing) > 10 else ''}")
    df = df.drop(columns=high_missing)

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=["object"]).columns

    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    df[categorical_cols] = df[categorical_cols].fillna("Unknown")

    remaining_null = df.isnull().sum().sum()
    print(f"      Remaining nulls after imputation: {remaining_null}")
    return df


def cap_outliers(df: pd.DataFrame, pct: float = 0.99) -> pd.DataFrame:
    """Cap outliers at the given percentile instead of dropping them."""
    print(f"[6/9] Capping outliers at {pct:.0%} percentile …")
    for col in OUTLIER_COLS:
        if col in df.columns:
            upper = df[col].quantile(pct)
            capped = (df[col] > upper).sum()
            if capped > 0:
                df[col] = df[col].clip(upper=upper)
                print(f"      {col}: capped {capped:,} values above {upper:,.1f}")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows."""
    print("[7/9] Removing duplicates …")
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    print(f"      Removed {before - after:,} duplicate rows")
    return df


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Label-encode categorical columns.
    Returns the dataframe and a dict of encoders for later inverse-transform.
    """
    print("[8/9] Encoding categorical variables …")
    encoders = {}

    # Clean 'int_rate' and 'revol_util' if they come in as strings
    for col in ["int_rate", "revol_util"]:
        if col in df.columns and df[col].dtype == object:
            df[col] = df[col].str.replace("%", "").astype(float)

    # Clean 'term'
    if "term" in df.columns and df["term"].dtype == object:
        df["term"] = df["term"].str.extract(r"(\d+)").astype(float)

    # Clean 'emp_length'
    if "emp_length" in df.columns:
        emp_map = {
            "< 1 year": 0, "1 year": 1, "2 years": 2, "3 years": 3,
            "4 years": 4, "5 years": 5, "6 years": 6, "7 years": 7,
            "8 years": 8, "9 years": 9, "10+ years": 10, "Unknown": 0,
        }
        df["emp_length"] = df["emp_length"].map(emp_map).fillna(0)

    # Label-encode remaining object columns
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for col in obj_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    print(f"      Encoded {len(obj_cols)} categorical columns")
    return df, encoders


def analyse_class_imbalance(df: pd.DataFrame) -> float:
    """Print class imbalance summary and return scale_pos_weight."""
    counts = df["default"].value_counts()
    ratio = counts[0] / counts[1]
    print(f"\n[9/9] Class Imbalance Summary")
    print(f"      Non-default: {counts[0]:,} ({counts[0]/len(df):.1%})")
    print(f"      Default:     {counts[1]:,} ({counts[1]/len(df):.1%})")
    print(f"      scale_pos_weight = {ratio:.2f}")
    return ratio


def validate_and_clean(df: pd.DataFrame, label: str = "dataset") -> pd.DataFrame:
    """
    Final safety pass — guarantees the saved CSV has zero NaN / Inf values.

    Strategy (in order):
      1. Replace ±Inf with NaN so they are caught by the same imputation.
      2. Numeric columns  → fill NaN with column median (robust to skew).
      3. Object columns   → fill NaN with 'Unknown'.
      4. Any remaining NaN (e.g. all-NaN column medians) → fill with 0.
      5. Assert zero remaining nulls and raise if found.
    """
    print(f"\n[Final] Validating & cleaning {label} …")

    # Step 1 — replace Inf
    inf_count = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
    if inf_count > 0:
        print(f"        Replacing {inf_count:,} ±Inf values with NaN")
        df = df.replace([np.inf, -np.inf], np.nan)

    # Step 2 — numeric NaN → median
    num_cols = df.select_dtypes(include=[np.number]).columns
    num_nulls = df[num_cols].isnull().sum().sum()
    if num_nulls > 0:
        print(f"        Imputing {num_nulls:,} numeric NaN values with column median")
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Step 3 — object & category NaN → 'Unknown'
    obj_cols = df.select_dtypes(include=["object", "category"]).columns
    obj_nulls = df[obj_cols].isnull().sum().sum()
    if obj_nulls > 0:
        print(f"        Filling {obj_nulls:,} categorical NaN values with 'Unknown'")
        for col in obj_cols:
            if df[col].isnull().any():
                if df[col].dtype.name == "category" and "Unknown" not in df[col].cat.categories:
                    df[col] = df[col].cat.add_categories(["Unknown"])
                df[col] = df[col].fillna("Unknown")

    # Step 4 — catch-all for columns whose median is itself NaN (all-NaN numeric columns)
    still_null = df.isnull().sum().sum()
    if still_null > 0:
        print(f"        Catch-all: filling {still_null:,} remaining NaN with 0")
        for col in df.columns:
            if df[col].isnull().any():
                if df[col].dtype.name == "category" and 0 not in df[col].cat.categories:
                    df[col] = df[col].cat.add_categories([0])
                df[col] = df[col].fillna(0)

    # Step 5 — assert
    final_null = df.isnull().sum().sum()
    assert final_null == 0, f"Still {final_null} NaN values after cleaning!"
    print(f"        Zero NaN values confirmed. Shape: {df.shape[0]:,} x {df.shape[1]}")
    return df


# ─────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────

def run_preprocessing(nrows: int = None) -> pd.DataFrame:
    """
    Run the full preprocessing pipeline.

    Parameters
    ----------
    nrows : int, optional
        Limit rows for faster testing. None = load full dataset.

    Returns
    -------
    pd.DataFrame
        Cleaned and encoded dataframe, also saved to data/loan_clean.csv.
    """
    print("=" * 55)
    print("  Credit Risk — Data Preprocessing Pipeline")
    print("=" * 55)

    df = load_raw(RAW_PATH, nrows=nrows)
    df = filter_completed_loans(df)
    df = create_target(df)
    df = drop_post_origination_columns(df)
    df = analyse_missing(df)
    df = cap_outliers(df)
    df = remove_duplicates(df)
    df, encoders = encode_categoricals(df)
    ratio = analyse_class_imbalance(df)

    # Derive FICO average before saving
    if "fico_range_low" in df.columns and "fico_range_high" in df.columns:
        df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2

    # ── Final validation: guarantee zero NaN / Inf before saving ──
    df = validate_and_clean(df, label="loan_clean.csv")

    print(f"\nFinal dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"    Saving to {CLEAN_PATH} …")
    df.to_csv(CLEAN_PATH, index=False)
    print("    Done.\n")

    return df


if __name__ == "__main__":
    run_preprocessing()
