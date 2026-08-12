# Credit Risk & Expected Loss Analytics Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-orange)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-green)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> ⚠️ **Disclaimer**: This is a **portfolio analytics and research model** built for educational purposes. It is **not** a production lending decision system and should not be used to make actual credit decisions.

---

An end-to-end credit risk analytics framework that answers:

> *Should a financial institution approve this loan, how risky is the borrower, and what is the potential expected loss?*

Built on the public **LendingClub** historical loan dataset (~890k observations), this project covers the complete risk analytics pipeline:

```
Data → Risk Model → Probability of Default → Risk Segmentation → Expected Loss → Business Dashboard
```

---

## Table of Contents

- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Expected Loss Framework](#expected-loss-framework)
- [Models & Performance](#models--performance)
- [Dashboard](#dashboard)
- [Getting Started](#getting-started)
- [Dataset](#dataset)

---

## Project Structure

```
credit-risk-analytics/
│
├── data/
│   └── README.md               ← Dataset download instructions
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_evaluation.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py   ← Cleaning, encoding, target creation
│   ├── feature_engineering.py  ← FICO bands, DTI bands, derived features
│   ├── train.py                ← LR / DT / RF / XGBoost training
│   ├── predict.py              ← Inference API
│   ├── explainability.py       ← SHAP global + local explanations
│   └── expected_loss.py        ← EL = PD × LGD × EAD engine
│
├── dashboard/
│   ├── app.py                  ← Streamlit entry point
│   └── pages/
│       ├── 1_Executive_Overview.py
│       ├── 2_Risk_Segmentation.py
│       ├── 3_Borrower_Analysis.py
│       ├── 4_Model_Performance.py
│       └── 5_Loan_Assessment.py
│
├── models/                     ← Serialised model files (git-ignored)
├── reports/
│   ├── model_results.md
│   └── figures/
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Methodology

### Phase 1 — Data Preparation
- Missing-value analysis (drop >40% missing, median/mode imputation otherwise)
- Outlier capping at 99th percentile (`annual_inc`, `loan_amnt`, `dti`)
- Duplicate detection and removal
- **Target creation**: Filter to completed loans (`Fully Paid` / `Charged Off`); map `Charged Off` + `Default` → 1, `Fully Paid` → 0
- Categorical encoding (label encoding for trees, OHE for logistic regression)
- Class imbalance handling (~82% non-default, ~18% default): `class_weight='balanced'` and `scale_pos_weight`

### Phase 2 — Exploratory Analysis
Business questions answered with charts:
- Default rate by FICO band
- Default rate by DTI band
- Default rate by loan purpose
- Interest rate vs borrower risk
- Loan amount vs default probability
- Risk distribution by borrower segment

### Phase 3 — Model Comparison

| Model | Key Setting |
|-------|-------------|
| Logistic Regression | `C=0.1`, `class_weight='balanced'` |
| Decision Tree | `max_depth=8`, `class_weight='balanced'` |
| Random Forest | `n_estimators=300`, `class_weight='balanced'` |
| XGBoost | `scale_pos_weight=4.5`, `eval_metric='aucpr'` |

Metrics: **ROC-AUC · PR-AUC · F1 · Precision · Recall · Brier Score**  
*(Accuracy is intentionally de-emphasised for imbalanced credit data)*

### Phase 4 — Explainability (SHAP)

Uses `shap.TreeExplainer` for XGBoost (exact, fast).

Example risk driver output:
```
HIGH RISK   → high dti (+0.34) | low fico (+0.28) | high revol_util (+0.21)
LOW RISK    → low dti (-0.19)  | high fico (-0.25) | clean credit history (-0.11)
```

---

## Expected Loss Framework

```
EL = PD × LGD × EAD
```

| Component | Estimation |
|-----------|-----------|
| **PD** (Probability of Default) | XGBoost `predict_proba` |
| **LGD** (Loss Given Default) | 0.90 default (unsecured personal loans, ~10% empirical recovery); configurable slider |
| **EAD** (Exposure at Default) | `loan_amnt` as proxy |

**Risk Segmentation:**

| Segment | PD Threshold | Decision |
|---------|-------------|----------|
| 🟢 Low | PD < 0.15 | ✅ Approve |
| 🟡 Medium | 0.15 ≤ PD < 0.35 | 🔍 Review |
| 🔴 High | PD ≥ 0.35 | ❌ Reject |

---

## Dashboard

Five-page interactive Streamlit dashboard:

| Page | Content |
|------|---------|
| **Executive Overview** | KPI cards: total loans, exposure, default rate, portfolio EL |
| **Risk Segmentation** | Low/Medium/High risk distribution, PD histogram |
| **Borrower Analysis** | Default rate by FICO, DTI, purpose, income band |
| **Model Performance** | ROC/PR curves (all 4 models), confusion matrix, feature importance |
| **Individual Loan Assessment** | Live PD prediction + SHAP waterfall + EL + Approve/Review/Reject |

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
See [`data/README.md`](data/README.md) for instructions.

### 5. Run the full pipeline
```bash
# Preprocess data
python src/data_preprocessing.py

# Train all models
python src/train.py

# Compute Expected Loss
python src/expected_loss.py

# Launch dashboard
streamlit run dashboard/app.py
```

### 6. Explore notebooks
```bash
jupyter notebook notebooks/
```

---

## Models & Performance

> Run `python src/train.py` to populate actual metrics. Results are written to [`reports/model_results.md`](reports/model_results.md).

---

## Dataset

The raw dataset is not included in this repository due to size (~1.3 GB).  
See [`data/README.md`](data/README.md) for download instructions.

**Source**: LendingClub public loan data via Kaggle  
**Coverage**: 2007–2018 (~890k accepted loan applications, 140+ variables)

---

## Resume Bullets

> *Replace metric placeholders with actual values after running the pipeline.*

**Credit Risk & Expected Loss Analytics Platform** | Python · XGBoost · SHAP · Streamlit

- Developed an end-to-end credit risk analytics framework to estimate borrower Probability of Default (PD), segment loans by risk tier, and quantify portfolio-level Expected Loss (EL = PD × LGD × EAD) using ~890k historical LendingClub loan records.
- Compared Logistic Regression, Decision Tree, Random Forest, and XGBoost using ROC-AUC, PR-AUC, F1, and calibration metrics, selecting the optimal model based on risk-management objectives under class imbalance (~18% default rate).
- Applied SHAP-based explainability (TreeExplainer) to surface borrower-level risk drivers and built a five-page Streamlit dashboard for portfolio monitoring, risk segmentation, model evaluation, and individual loan assessment.

---

## License

MIT License — see [LICENSE](LICENSE)
