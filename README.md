# Credit Risk & Expected Loss Analytics Platform

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1%2B-orange)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-green)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikit-learn)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Credit risk modelling and loan default prediction in Python.** This project estimates each borrower's probability of default (PD) with machine learning, explains the prediction with SHAP, and turns it into Expected Loss (PD × LGD × EAD) in an interactive Streamlit dashboard.

> ⚠️ **Disclaimer**: This is a **portfolio analytics and research model** built for educational purposes. It is **not** a production lending decision system and should not be used to make actual credit decisions.

---

## Overview

An end-to-end credit risk analytics framework that answers the core question faced by every financial institution:

> *"Should we approve this loan, how risky is the borrower, and what is our potential Expected Loss?"*

Built on the public **LendingClub** accepted-loans dataset (2.26 million loans issued 2007–2018, of which about 1.35 million had a known final outcome).

```
Raw data → Preprocessing → Feature engineering → PD model → SHAP → Expected Loss → Dashboard
```

---

## Results

Everything between the markers below is written by `src/report.py` from the saved run. No metric is typed by hand.

<!-- RESULTS:START -->
Trained on 943,669 loans, tuned on 202,215 and tested on 202,215 held-out loans (1,348,099 completed loans in total, 20.0% default rate, 40 features).

### Model comparison (test set)

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Brier | Threshold |
|---|---|---|---|---|---|---|---|
| **XGBoost** ⭐ | 0.7325 | 0.4078 | 0.4472 | 0.3470 | 0.6286 | 0.1413 | 0.22 |
| Random Forest | 0.7186 | 0.3879 | 0.4343 | 0.3263 | 0.6493 | 0.1442 | 0.21 |
| Logistic Regression | 0.7172 | 0.3852 | 0.4347 | 0.3358 | 0.6161 | 0.1440 | 0.21 |
| Decision Tree | 0.7043 | 0.3650 | 0.4226 | 0.3277 | 0.5947 | 0.1459 | 0.22 |

⭐ Selected on validation ROC-AUC. Thresholds maximise F1 on the validation set. For reference, ranking borrowers by LendingClub's interest rate alone gives a test ROC-AUC of 0.6828.

### Overfitting and calibration checks

| Model | Train AUC | Validation AUC | Test AUC | Train − test | Mean predicted PD | Actual default rate |
|---|---|---|---|---|---|---|
| XGBoost | 0.7546 | 0.7303 | 0.7325 | +0.0221 | 19.97% | 19.98% |
| Random Forest | 0.7343 | 0.7173 | 0.7186 | +0.0158 | 19.97% | 19.98% |
| Logistic Regression | 0.7170 | 0.7157 | 0.7172 | -0.0001 | 19.96% | 19.98% |
| Decision Tree | 0.7093 | 0.7031 | 0.7043 | +0.0050 | 20.00% | 19.98% |

### Out-of-time check

XGBoost retrained on 36-month loans issued 2007-2014 (337,996) and tested on those issued in 2015 (283,026): **ROC-AUC 0.7034**, mean predicted PD 12.63% vs actual 14.89%.

### Expected Loss (test set)

| Segment | Loans | Avg PD | Actual default rate | Total lent | Expected Loss | EL rate |
|---|---|---|---|---|---|---|
| Low | 89,093 | 8.6% | 8.5% | $1,169.4M | $64.4M | 5.5% |
| Medium | 84,504 | 23.3% | 23.3% | $1,230.5M | $188.8M | 15.3% |
| High | 28,618 | 45.7% | 45.8% | $516.3M | $154.1M | 29.9% |

Total: $407.3M Expected Loss on $2,916.1M lent (14.0%).

### Top risk drivers (mean |SHAP value|)

1. `int_rate` — higher values increase risk
2. `term` — higher values increase risk
3. `dti` — higher values increase risk
4. `acc_open_past_24mths` — higher values increase risk
5. `loan_to_income` — higher values increase risk
6. `tot_hi_cred_lim` — higher values reduce risk
7. `home_ownership`
8. `fico_avg` — higher values reduce risk
<!-- RESULTS:END -->

---

## Project Structure

```
credit-risk-analytics/
├── data/README.md                  ← Dataset download instructions
├── src/
│   ├── data_preprocessing.py       ← Column allowlist, target, parsing
│   ├── feature_engineering.py      ← Derived features and EDA charts
│   ├── preprocessor.py             ← Outlier capping, fitted on training data only
│   ├── train.py                    ← Training, evaluation, out-of-time check
│   ├── predict.py                  ← Scoring API
│   ├── explainability.py           ← SHAP
│   ├── expected_loss.py            ← EL = PD × LGD × EAD
│   └── report.py                   ← Writes results into this README
├── dashboard/                      ← Five-page Streamlit app
├── notebooks/                      ← Walkthrough of each phase
├── tests/                          ← Data, scoring and pipeline tests
├── reports/model_results.md
├── download_dataset.py
├── run_pipeline.py                 ← Runs everything
└── requirements.txt
```

---

## Methodology

### How the data is prepared

- **Application-time data only.** The model uses only columns known when the loan was issued. Payments, recoveries, hardship and settlement flags, and the borrower's latest FICO are excluded.
- **Split first, fit second.** Data is split 70/15/15, stratified by outcome. Outlier caps, imputation, encoding and scaling are fitted on the training split only.
- **Test set never used for choices.** XGBoost's tree count, the best model and the F1 threshold are all chosen on validation data.
- **Deduplicated by loan ID**, so one loan cannot appear in two splits.

### How overfitting and underfitting are checked

- Train, validation and test ROC-AUC are reported side by side.
- Tree depth and leaf sizes are limited, and XGBoost stops adding trees when validation loss stops improving.
- An out-of-time check trains on older loans and tests on newer ones.
- Results are compared with a simple baseline: LendingClub's own interest rate.

### Calibrated probabilities

Expected Loss needs probabilities that match real default rates, so the models are trained without class re-weighting. Re-weighting barely changes how borrowers are ranked, but it inflates every predicted probability. Class imbalance is handled by choosing the decision threshold on validation data instead.

### Features

| Group | Details |
|-------|---------|
| Loan | amount, term, interest rate, instalment, purpose, application type |
| Borrower | income, employment length, home ownership, income verification, DTI |
| Credit file | FICO, utilisation, delinquencies, inquiries, account counts, balances and limits |
| Derived | `fico_avg`, `loan_to_income`, `credit_history_years`, `emp_length_missing` |

`grade` and `sub_grade` are left out because the interest rate already reflects them. ZIP code and state are left out because location can act as a proxy for protected characteristics.

### Models

| Model | Key settings |
|-------|--------------|
| Logistic Regression | `C=0.1` |
| Decision Tree | `max_depth=8`, `min_samples_leaf=200` |
| Random Forest | 300 trees, `max_depth=12`, `min_samples_leaf=50`, 25% of rows per tree |
| XGBoost | `max_depth=5`, `learning_rate=0.05`, up to 1,500 trees with early stopping on validation loss |

### Expected Loss

```
EL = PD × LGD × EAD
```

| Component | Meaning | Value used |
|-----------|---------|------------|
| **PD** | Probability of default | Model output |
| **LGD** | Share of the balance owed at default that is never recovered | 0.90 (charged-off loans in this dataset averaged 0.91) |
| **EAD** | Balance still owed at default | 72% of the loan amount (average for charged-off loans in this dataset) |

LGD and EAD are portfolio averages, not loan-level estimates. This is not an IFRS 9 Expected Credit Loss implementation.

| Segment | PD | Illustrative decision |
|---------|----|-----------------------|
| 🟢 Low | below 15% | ✅ Approve |
| 🟡 Medium | 15% to 35% | 🔍 Manual review |
| 🔴 High | 35% or more | ❌ Reject |

These thresholds are illustrative and are not taken from a real lender.

### Limitations

- **Accepted loans only.** The data covers people LendingClub approved, so results may not carry over to all applicants.
- **Unfinished loans are excluded.** For recent years, the loans that already have an outcome are not a random sample of those issued.
- **Default rates drift.** The out-of-time check shows how far predicted and actual rates move apart on newer loans. A live model would need regular recalibration.
- **The interest rate is LendingClub's own risk assessment**, so part of the model's accuracy comes from their underwriting.

---

## Interactive Dashboard

Five-page Streamlit dashboard, using only loans held out from training — launch with `streamlit run dashboard/app.py`:

| Page | Content |
|------|---------|
| **1. Executive Overview** | Loans, amount lent, Expected Loss, predicted vs actual default rate |
| **2. Risk Segmentation** | Low/Medium/High distribution, PD histogram, EL by tier |
| **3. Borrower Analysis** | Default rate by FICO band, DTI band, loan purpose, income band |
| **4. Model Performance** | Metrics, overfitting checks, ROC/PR/calibration curves, confusion matrices, SHAP |
| **5. Individual Loan Assessment** | Live PD prediction, SHAP explanation, EL calculation, Approve/Review/Reject |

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
# Quick mode: random sample of 100k completed loans
python run_pipeline.py --quick

# Full dataset
python run_pipeline.py
```

### 6. Run the tests
```bash
pytest
```

### 7. Launch the dashboard
```bash
streamlit run dashboard/app.py
# Opens at http://localhost:8501
```

---

## Dataset

The raw dataset is not included due to size (1.6 GB uncompressed).

| Property | Value |
|----------|-------|
| **Source** | LendingClub public loan data via [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) |
| **Coverage** | 2007–2018 accepted loan applications |
| **Size** | 2,260,701 rows × 151 columns |
| **Key Variables** | `loan_amnt`, `int_rate`, `annual_inc`, `dti`, `fico_range_low`, `fico_range_high`, `purpose`, `term`, `emp_length`, `loan_status` |

---

## License

MIT License — see [LICENSE](LICENSE)
