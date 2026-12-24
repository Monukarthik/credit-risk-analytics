"""
src/data_preprocessing.py
=========================
Phase 1 - Data preparation.

  1. Read only an explicit ALLOWLIST of columns known when the loan was issued.
     Post-origination fields (payments, recoveries, hardship / settlement flags,
     last FICO, ...) are never loaded.
  2. Keep loans with a known final outcome and build the binary target.
  3. Parse text fields (term, employment length, percentages, dates).
  4. Remove duplicate loans.
  5. Save data/loan_clean.csv.

Nothing here is estimated from the data: missing values stay missing, and there
is no capping or encoding. Those steps are fitted on the training split only,
inside the model pipeline (see src/train.py).

Usage:
    python src/data_preprocessing.py
"""

import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

RAW_PATH = os.path.join(BASE_DIR, "data", "loan.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "loan_clean.csv")

RANDOM_STATE = 42

# ── Columns known at origination ─────────────────────────────────────────────
RAW_NUMERIC = [
    "loan_amnt", "term", "int_rate", "installment", "emp_length", "annual_inc",
    "dti", "delinq_2yrs", "fico_range_low", "fico_range_high",
    "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc", "collections_12_mths_ex_med", "acc_now_delinq", "mort_acc",
    "pub_rec_bankruptcies", "tax_liens", "acc_open_past_24mths", "avg_cur_bal",
    "bc_open_to_buy", "bc_util", "mo_sin_old_rev_tl_op", "mo_sin_rcnt_tl",
    "num_actv_rev_tl", "num_tl_op_past_12m", "pct_tl_nvr_dlq",
    "percent_bc_gt_75", "tot_cur_bal", "tot_hi_cred_lim", "total_bc_limit",
]
RAW_CATEGORICAL = [
    "home_ownership", "verification_status", "purpose", "application_type",
]
RAW_DATES = ["issue_d", "earliest_cr_line"]

# ── Never allowed as model inputs ────────────────────────────────────────────
# These are only filled in or updated after the loan is issued.
POST_ORIGINATION_COLS = [
    "loan_status", "recoveries", "collection_recovery_fee",
    "total_pymnt", "total_pymnt_inv", "total_rec_prncp", "total_rec_int",
    "total_rec_late_fee", "out_prncp", "out_prncp_inv", "last_pymnt_d",
    "last_pymnt_amnt", "next_pymnt_d", "last_credit_pull_d",
    "last_fico_range_low", "last_fico_range_high", "pymnt_plan",
    "hardship_flag", "hardship_type", "hardship_reason", "hardship_status",
    "hardship_amount", "hardship_start_date", "hardship_end_date",
    "hardship_length", "hardship_dpd", "hardship_loan_status",
    "hardship_payoff_balance_amount", "hardship_last_payment_amount",
    "deferral_term", "payment_plan_start_date",
    "orig_projected_additional_accrued_interest", "debt_settlement_flag",
    "debt_settlement_flag_date", "settlement_status", "settlement_date",
    "settlement_amount", "settlement_percentage", "settlement_term",
]

GOOD_STATUSES = [
    "Fully Paid",
    "Does not meet the credit policy. Status:Fully Paid",
]
BAD_STATUSES = [
    "Charged Off",
    "Default",
    "Does not meet the credit policy. Status:Charged Off",
]


def load_completed_loans(path: str = RAW_PATH, chunksize: int = 250_000) -> pd.DataFrame:
    """Read the allowlisted columns, keeping only loans with a known outcome."""
    print(f"[1/4] Loading completed loans from {path} ...")
    wanted = {"id", "loan_status", *RAW_NUMERIC, *RAW_CATEGORICAL, *RAW_DATES}
    parts, total = [], 0
    reader = pd.read_csv(
        path, usecols=lambda c: c in wanted, dtype=str, chunksize=chunksize
    )
    for chunk in reader:
        total += len(chunk)
        parts.append(chunk[chunk["loan_status"].isin(GOOD_STATUSES + BAD_STATUSES)])
    df = pd.concat(parts, ignore_index=True)
    missing = wanted - set(df.columns)
    if missing:
        raise ValueError(f"Columns missing from {path}: {sorted(missing)}")
    print(f"      {total:,} rows read, {len(df):,} completed loans kept")
    return df


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """1 = charged off / default, 0 = fully paid. Drops loan_status."""
    df = df.copy()
    df["default"] = df["loan_status"].isin(BAD_STATUSES).astype("int8")
    print(f"[2/4] Target created: default rate {df['default'].mean():.2%}")
    return df.drop(columns="loan_status")


def parse_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert text columns to numbers and dates. Unparseable values become NaN."""
    print("[3/4] Parsing columns ...")
    df = df.copy()
    # " 36 months" -> 36
    df["term"] = df["term"].astype("string").str.extract(r"(\d+)", expand=False)
    # "< 1 year" -> 0, "10+ years" -> 10, missing stays missing
    emp = df["emp_length"].astype("string")
    years = emp.str.extract(r"(\d+)", expand=False)
    df["emp_length"] = years.mask(emp.str.startswith("<").fillna(False), "0")
    for col in ("int_rate", "revol_util"):
        df[col] = df[col].astype("string").str.rstrip("%")

    for col in RAW_NUMERIC:
        values = pd.to_numeric(df[col], errors="coerce").astype("float64")
        df[col] = values.replace([np.inf, -np.inf], np.nan).astype("float32")

    # DTI is a ratio: negative values and the 999 placeholder are not real data
    df["dti"] = df["dti"].where((df["dti"] >= 0) & (df["dti"] < 999))

    # A handful of loans use rare home_ownership codes
    df["home_ownership"] = df["home_ownership"].replace({"ANY": "OTHER", "NONE": "OTHER"})

    issue = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    first = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
    df["credit_history_years"] = ((issue - first).dt.days / 365.25).astype("float32")
    df["issue_year"] = issue.dt.year
    return df.drop(columns=RAW_DATES)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop repeated loan ids so one loan cannot be in both train and test."""
    before = len(df)
    df = df.drop_duplicates(subset="id").drop(columns="id")
    print(f"[4/4] Removed {before - len(df):,} duplicate loans")
    return df


def run_preprocessing(sample_size: int = None, raw_path: str = RAW_PATH,
                      out_path: str = CLEAN_PATH) -> pd.DataFrame:
    """
    Run preprocessing and save the result.

    sample_size: optional RANDOM sample of completed loans for quick runs. (The
    raw file is ordered by date, so taking the first N rows would be biased.)
    """
    df = load_completed_loans(raw_path)
    df = create_target(df)
    df = parse_columns(df)
    df = remove_duplicates(df)
    if sample_size and sample_size < len(df):
        df = df.sample(sample_size, random_state=RANDOM_STATE)
    df = df.reset_index(drop=True)

    unexpected = set(df.columns) & set(POST_ORIGINATION_COLS)
    if unexpected:
        raise AssertionError(f"Post-origination columns present: {unexpected}")

    df.to_csv(out_path, index=False)
    print(f"      Saved {len(df):,} rows x {df.shape[1]} columns -> {out_path}\n")
    return df


if __name__ == "__main__":
    run_preprocessing()
