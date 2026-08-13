# Credit Risk & Expected Loss Analytics Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-orange)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-green)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> ⚠️ **Disclaimer**: This is a **portfolio analytics and research model** built for educational purposes. It is **not** a production lending decision system and should not be used to make actual credit decisions.

---

## Overview

An end-to-end credit risk analytics framework that answers the core question faced by every financial institution:

> *"Should we approve this loan, how risky is the borrower, and what is our potential Expected Loss?"*

Built on the public **LendingClub** historical loan dataset (~890,000 observations, 75+ variables, 2007–2018), this project covers the **complete Basel II-aligned credit risk pipeline**:

```
Raw Data → Preprocessing → Feature Engineering → PD Model → Risk Segmentation → EL Engine → Dashboard
```

---

## Key Results

### Model Comparison (Test Set — 87,892 loans, 20% default rate)

| Model | ROC-AUC | PR-AUC | F1 (Optimal) | Brier Score |
|-------|---------|--------|--------------|-------------|
| **Logistic Regression** ⭐ | **0.7886** | **0.5771** | **0.5086** | 0.1780 |
| XGBoost | 0.7869 | 0.5773 | 0.5147 | **0.1607** |
| Random Forest | 0.7819 | 0.5404 | 0.5041 | 0.1821 |
| Decision Tree | 0.7666 | 0.5426 | 0.4963 | 0.1851 |

> Accuracy intentionally de-emphasized — credit models are evaluated on **discrimination power (ROC-AUC)**, **precision-recall tradeoff (PR-AUC)**, and **calibration (Brier Score)** under class imbalance.

### Portfolio Expected Loss Summary (100k Loan Sample)

| Risk Segment | # Loans | Avg PD | Total Exposure | Expected Loss | EL Rate |
|-------------|---------|--------|----------------|---------------|---------|
| 🟢 Low | 4,249 | 11.0% | $64.9M | $6.3M | 9.8% |
| 🟡 Medium | 17,012 | 25.4% | $222.3M | $50.4M | 22.7% |
| 🔴 High | 28,739 | 58.2% | $429.5M | $234.0M | 54.5% |

---

## Project Structure

```
credit-risk-analytics/
│
├── data/
│   └── README.md                   ← Dataset download instructions (Kaggle)
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py       ← Cleaning, imputation, encoding, target creation
│   ├── feature_engineering.py      ← FICO bands, DTI bands, loan-to-income ratio
│   ├── train.py                    ← LR / DT / RF / XGBoost training & evaluation
│   ├── predict.py                  ← Inference API for single-loan scoring
│   ├── explainability.py           ← SHAP TreeExplainer global + local plots
│   └── expected_loss.py            ← EL = PD × LGD × EAD engine + segmentation
│
├── dashboard/
│   ├── app.py                      ← Streamlit multi-page entry point
│   └── pages/
│       ├── 1_Executive_Overview.py   ← KPI cards, portfolio summary
│       ├── 2_Risk_Segmentation.py    ← Risk tier distribution + PD histogram
│       ├── 3_Borrower_Analysis.py    ← Default rate by FICO, DTI, purpose, income
│       ├── 4_Model_Performance.py    ← ROC/PR curves, confusion matrix, feature importance
│       └── 5_Loan_Assessment.py      ← Live loan scorer + SHAP waterfall + EL output
│
├── models/                         ← Serialised model .pkl files (git-ignored)
├── reports/
│   ├── model_results.md
│   └── figures/                    ← EDA, SHAP, ROC/PR, EL charts
│
├── run_pipeline.py                 ← One-command pipeline orchestrator
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Methodology

### Phase 1 — Data Preparation

- **Missing-value analysis**: Drop columns with >40% missing; median imputation for numeric, mode for categorical
- **Outlier capping**: Winsorize at 99th percentile for `annual_inc`, `dti`, `revol_bal`, `installment`
- **Duplicate removal**: Exact row deduplication
- **Target engineering**: Filter to completed loans (`Fully Paid` / `Charged Off`); map `Charged Off` + `Default` → 1 (bad), `Fully Paid` → 0 (good)
- **Leakage prevention**: All post-origination variables (recovery amounts, total collected) dropped before training
- **Class imbalance**: ~80% non-default, ~20% default (4:1 ratio) handled via `class_weight='balanced'` and `scale_pos_weight`
- **Validation**: Final `validate_and_clean()` step asserts zero NaN/Inf in saved CSVs

### Phase 2 — Feature Engineering

| Feature | Description |
|---------|-------------|
| `fico_avg` | Mean of `fico_range_low` and `fico_range_high` |
| `fico_band` | Poor / Fair / Good / Very Good / Exceptional bands |
| `dti_band` | Low (<15%) / Medium (15-30%) / High (>30%) |
| `loan_to_income` | `loan_amnt / annual_inc` — affordability ratio |
| `income_band` | Borrower income tier (<$40k to >$150k) |

### Phase 3 — Model Comparison

| Model | Key Hyperparameters |
|-------|---------------------|
| Logistic Regression | `C=0.1`, `class_weight='balanced'`, `solver='lbfgs'` |
| Decision Tree | `max_depth=8`, `class_weight='balanced'` |
| Random Forest | `n_estimators=300`, `class_weight='balanced'`, `max_features='sqrt'` |
| XGBoost | `scale_pos_weight=3.99`, `eval_metric='aucpr'`, `max_depth=6` |

**Evaluation metrics**: ROC-AUC · PR-AUC · F1 (threshold-optimized on **validation set**, applied once to test) · Precision · Recall · Brier Score

> **Methodology note**: The decision threshold that maximises F1 is selected on the **validation set** (15% of data) and then applied once to the held-out **test set**. The imputer is fitted exclusively on training data. This eliminates both threshold-search leakage and imputation leakage.

### Phase 4 — SHAP Explainability

Uses `shap.TreeExplainer` on XGBoost (exact, fast, order-consistent).

Top risk drivers (by mean |SHAP value|):
1. `int_rate` — higher rate → higher default risk
2. `term` — 60-month loans default more than 36-month
3. `dti` — debt-to-income ratio
4. `revol_util` — revolving credit utilization
5. `fico_avg` — FICO score (negative impact on default probability)

---

## Expected Loss Analytics Framework

```
EL = PD × LGD × EAD
```

> ⚠️ **Scope note**: This is a **portfolio analytics and decision-support tool**, not a full IFRS 9 Expected Credit Loss implementation. LGD is a configurable assumption (not empirically estimated per loan from recovery data). EAD is proxied by `loan_amnt`. For a finance interview, describe this as "Expected Loss analytics" — not an IFRS 9 ECL model.

| Component | Definition | Estimation Method |
|-----------|-----------|-------------------|
| **PD** — Probability of Default | Likelihood borrower fails to repay | ML model `predict_proba` |
| **LGD** — Loss Given Default | Fraction of exposure lost if default | Fixed assumption: 0.90 (configurable; reflects ~10% recovery rate on unsecured personal loans) |
| **EAD** — Exposure at Default | Amount at risk at time of default | `loan_amnt` (conservative proxy for outstanding principal) |

### Risk Segmentation & Illustrative Decision Rules

> ⚙️ **These thresholds are illustrative policy boundaries** for portfolio analytics demonstration. They are not calibrated to a real lender's approval policy or derived from a cost-function optimisation. They are fully configurable for scenario analysis.

| Segment | PD Threshold | Decision |
|---------|-------------|----------|
| 🟢 Low Risk | PD < 0.15 | ✅ Approve |
| 🟡 Medium Risk | 0.15 ≤ PD < 0.35 | 🔍 Manual Review |
| 🔴 High Risk | PD ≥ 0.35 | ❌ Reject |

---

## Interactive Dashboard

Five-page Streamlit dashboard — launch with `streamlit run dashboard/app.py`:

| Page | Content |
|------|---------|
| **1. Executive Overview** | Total loans, exposure, default rate, portfolio EL — KPI summary cards |
| **2. Risk Segmentation** | Low/Medium/High distribution, PD histogram, EL by tier |
| **3. Borrower Analysis** | Default rate by FICO band, DTI band, loan purpose, income band |
| **4. Model Performance** | ROC/PR curves for all 4 models, confusion matrix, top feature importances |
| **5. Individual Loan Assessment** | Live PD prediction, SHAP waterfall explanation, EL calculation, Approve/Review/Reject |

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/Monukarthik/credit-risk-analytics.git
cd credit-risk-analytics
```

### 2. Create virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the dataset
```bash
python download_dataset.py
```
Or see [`data/README.md`](data/README.md) for manual Kaggle download instructions.

### 5. Run the full pipeline (one command)
```bash
# Quick mode: 100k rows (~2 minutes)
python run_pipeline.py --quick

# Full dataset: ~890k rows
python run_pipeline.py
```

### 6. Launch the dashboard
```bash
streamlit run dashboard/app.py
# Opens at http://localhost:8501
```

---

## Dataset

The raw dataset is not included due to size (~1.3 GB uncompressed).

| Property | Value |
|----------|-------|
| **Source** | LendingClub public loan data via [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) |
| **Coverage** | 2007–2018 accepted loan applications |
| **Size** | ~890,000 rows × 150+ columns |
| **Key Variables** | `loan_amnt`, `int_rate`, `annual_inc`, `dti`, `fico_range_low`, `fico_range_high`, `purpose`, `term`, `emp_length`, `loan_status` |

---

## Resume Bullets

```
Credit Risk & Expected Loss Analytics Platform | Python · XGBoost · SHAP · Streamlit

• Built an end-to-end credit risk system on ~890k LendingClub loans achieving ROC-AUC 0.789
  and PR-AUC 0.577 on a held-out test set under 4:1 class imbalance.

• Compared LR, Decision Tree, Random Forest, and XGBoost across ROC-AUC, PR-AUC, F1,
  Precision, Recall, and Brier Score; handled imbalance via class_weight='balanced' and
  scale_pos_weight; selected best model using threshold-optimized F1.

• Applied SHAP TreeExplainer to surface top risk drivers (int_rate, term, dti, revol_util)
  and built a 5-page Streamlit dashboard covering portfolio KPIs, risk segmentation,
  borrower analysis, model evaluation, and live loan scoring with EL = PD × LGD × EAD.
```

---

## Related Keywords

`credit risk modelling` · `probability of default` · `expected loss` · `loss given default` ·
`exposure at default` · `LendingClub` · `XGBoost credit scoring` · `SHAP explainability` ·
`imbalanced classification` · `fintech machine learning` · `Basel II` · `loan default prediction` ·
`Streamlit financial dashboard` · `credit scorecard`

---

## License

MIT License — see [LICENSE](LICENSE)
