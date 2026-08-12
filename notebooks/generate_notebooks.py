"""
Script to generate the 4 Jupyter notebooks for the credit-risk-analytics project.
Run once: python notebooks/generate_notebooks.py
"""

import json, os

BASE = os.path.dirname(os.path.abspath(__file__))


def nb(cells):
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "cells": cells,
    }

def md(src): return {"cell_type":"markdown","metadata":{},"source":src,"id":"md"+src[:8].replace(" ","_")}
def code(src): return {"cell_type":"code","metadata":{},"source":src,"outputs":[],"execution_count":None,"id":"c"+src[:8].replace(" ","_")}


# ── Notebook 1 ──────────────────────────────────────────────────────────────
nb1 = nb([
    md("# 01 — Data Exploration\n\nThis notebook loads the raw LendingClub dataset and performs:\n- Shape and dtype inspection\n- Missing-value analysis\n- Class imbalance analysis\n- Feature distributions\n- Loan status breakdown"),
    code("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nimport warnings\nwarnings.filterwarnings('ignore')\nsns.set_theme(style='darkgrid')\n\n# Load raw data\ndf = pd.read_csv('../data/loan.csv', low_memory=False)\nprint(f'Shape: {df.shape}')"),
    md("## Basic Overview"),
    code("df.head(3)"),
    code("df.dtypes.value_counts()"),
    md("## loan_status Distribution\n\nWe must understand all possible values before creating our target variable."),
    code("print(df['loan_status'].value_counts(dropna=False))"),
    code("# Completed loans only (known outcome)\ncompleted = df[df['loan_status'].isin(['Fully Paid','Charged Off','Default'])]\nprint(f'Completed loans: {len(completed):,} ({len(completed)/len(df):.1%} of total)')"),
    md("## Create Binary Target"),
    code("completed = completed.copy()\ncompleted['default'] = completed['loan_status'].isin(['Charged Off','Default']).astype(int)\nprint(completed['default'].value_counts())\nprint(f'\\nDefault rate: {completed[\"default\"].mean():.2%}')\nprint(f'Imbalance ratio: {(completed[\"default\"]==0).sum()/(completed[\"default\"]==1).sum():.2f}:1')"),
    md("## Missing Value Analysis"),
    code("missing = df.isnull().mean().sort_values(ascending=False)\nmissing_pct = missing[missing > 0]\nprint(f'Columns with missing values: {len(missing_pct)}')\n\nfig, ax = plt.subplots(figsize=(12,5))\nmissing_pct[:30].plot.bar(ax=ax, color='#E53935')\nax.set_title('Top 30 Columns by Missing Value %', fontsize=13, fontweight='bold')\nax.set_ylabel('Missing Fraction')\nplt.xticks(rotation=45, ha='right')\nplt.tight_layout()\nplt.show()"),
    md("## Key Feature Distributions"),
    code("fig, axes = plt.subplots(2, 3, figsize=(15, 9))\ncols = ['loan_amnt','annual_inc','dti','int_rate','fico_range_low','revol_util']\ntitles = ['Loan Amount','Annual Income','DTI','Interest Rate','FICO Score','Revolving Util %']\n\nfor ax, col, title in zip(axes.flat, cols, titles):\n    if col in completed.columns:\n        completed[col].dropna().plot.hist(ax=ax, bins=50, color='#1565C0', edgecolor='white', alpha=0.85)\n        ax.set_title(title, fontsize=11, fontweight='bold')\n        ax.set_xlabel('')\nplt.suptitle('Key Feature Distributions', fontsize=14, fontweight='bold', y=1.01)\nplt.tight_layout()\nplt.show()"),
    md("## Correlation with Default"),
    code("numeric = completed.select_dtypes(include=[np.number]).columns.tolist()\ncorr_with_default = completed[numeric].corr()['default'].drop('default').sort_values()\n\nfig, ax = plt.subplots(figsize=(9,8))\ncorr_with_default.plot.barh(\n    ax=ax,\n    color=['#E53935' if v > 0 else '#4CAF50' for v in corr_with_default]\n)\nax.set_title('Feature Correlation with Default', fontsize=13, fontweight='bold')\nax.axvline(0, color='black', linewidth=0.8)\nplt.tight_layout()\nplt.show()"),
    md("## Summary\n\n- Dataset: ~890k rows, 140+ columns\n- Default rate: ~18% → class imbalance of ~4.5:1\n- Key predictors (by correlation): FICO, int_rate, dti, revol_util\n- Next: `02_feature_engineering.ipynb`"),
])

with open(os.path.join(BASE, "01_data_exploration.ipynb"), "w") as f:
    json.dump(nb1, f, indent=2)
print("✅  01_data_exploration.ipynb")


# ── Notebook 2 ──────────────────────────────────────────────────────────────
nb2 = nb([
    md("# 02 — Feature Engineering\n\nThis notebook covers:\n- Running the preprocessing pipeline\n- Derived features (FICO bands, DTI bands, loan-to-income)\n- EDA charts (default rate by segment)\n- Correlation heatmap"),
    code("import os, sys\nimport pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nimport warnings\nwarnings.filterwarnings('ignore')\nsns.set_theme(style='darkgrid')\n\nsys.path.insert(0, '..')\nfrom src.data_preprocessing import run_preprocessing\nfrom src.feature_engineering import add_derived_features, generate_all_eda_charts"),
    md("## Run Preprocessing Pipeline"),
    code("df = run_preprocessing()  # saves data/loan_clean.csv\nprint(df.shape)"),
    md("## Add Derived Features"),
    code("df = add_derived_features(df)\nprint('New features:', ['fico_avg','fico_band','dti_band','loan_to_income','income_band'])"),
    md("## Default Rate by FICO Band"),
    code("if 'fico_band' in df.columns and 'default' in df.columns:\n    grp = df.groupby('fico_band', observed=True)['default'].mean()\n    print(grp.to_string())\n    grp.mul(100).plot.bar(color=['#E53935' if v>15 else '#4CAF50' for v in grp*100])\n    plt.title('Default Rate (%) by FICO Band', fontweight='bold')\n    plt.ylabel('Default Rate (%)')\n    plt.xticks(rotation=30, ha='right')\n    plt.tight_layout()\n    plt.show()"),
    md("## Default Rate by DTI Band"),
    code("if 'dti_band' in df.columns and 'default' in df.columns:\n    grp = df.groupby('dti_band', observed=True)['default'].mean()\n    print(grp.to_string())"),
    md("## Default Rate by Loan Purpose"),
    code("if 'purpose' in df.columns and 'default' in df.columns:\n    grp = df.groupby('purpose')['default'].mean().sort_values(ascending=True)\n    grp.mul(100).plot.barh(color='#1565C0')\n    plt.title('Default Rate (%) by Loan Purpose', fontweight='bold')\n    plt.xlabel('Default Rate (%)')\n    plt.tight_layout()\n    plt.show()"),
    md("## Generate All EDA Charts"),
    code("generate_all_eda_charts(df)\nprint('Charts saved to reports/figures/')"),
    md("## Correlation Heatmap"),
    code("import matplotlib.pyplot as plt\ntop_cols = ['default','fico_avg','dti','annual_inc','loan_amnt','int_rate','revol_util','delinq_2yrs']\nvalid = [c for c in top_cols if c in df.columns]\ncorr = df[valid].corr()\n\nfig, ax = plt.subplots(figsize=(10,8))\nimport numpy as np\nmask = np.triu(np.ones_like(corr, dtype=bool))\nsns.heatmap(corr, mask=mask, annot=True, fmt='.2f', ax=ax, cmap='coolwarm', center=0, linewidths=0.5)\nax.set_title('Feature Correlation Heatmap', fontsize=13, fontweight='bold')\nplt.tight_layout()\nplt.show()"),
    md("## Summary\n\n- FICO score is the strongest single predictor of default\n- High DTI (>30%) is associated with significantly higher default rates\n- Small business and renewable energy loans have higher default rates\n- Next: `03_model_training.ipynb`"),
])

with open(os.path.join(BASE, "02_feature_engineering.ipynb"), "w") as f:
    json.dump(nb2, f, indent=2)
print("✅  02_feature_engineering.ipynb")


# ── Notebook 3 ──────────────────────────────────────────────────────────────
nb3 = nb([
    md("# 03 — Model Training\n\nTrains four credit risk models:\n1. Logistic Regression\n2. Decision Tree\n3. Random Forest\n4. XGBoost\n\nHandles class imbalance (~18% default rate)."),
    code("import os, sys\nsys.path.insert(0, '..')\nfrom src.train import run_training\n\ntrained_models, results, X_test, y_test = run_training()"),
    md("## View Results"),
    code("import pandas as pd\nres_df = pd.DataFrame(results)[['model','roc_auc','pr_auc','f1_opt','precision','recall','brier']]\nres_df = res_df.sort_values('roc_auc', ascending=False).reset_index(drop=True)\nprint(res_df.to_string(index=False))"),
    md("## Why Accuracy is Misleading"),
    code("# With ~18% default rate, predicting ALL non-default gives:\nprint(f'Naive accuracy (predict all 0): {(y_test==0).mean():.1%}')\nprint('This is why we use ROC-AUC and PR-AUC as primary metrics.')"),
    md("## class_weight vs scale_pos_weight"),
    code("# class_weight='balanced' automatically computes weights:\n# weight_i = n_samples / (n_classes * count_i)\nimport numpy as np\nn = len(y_test)\nn_pos = (y_test==1).sum()\nn_neg = (y_test==0).sum()\nprint(f'Recommended scale_pos_weight for XGBoost: {n_neg/n_pos:.2f}')"),
    md("## Summary\n- XGBoost typically achieves highest ROC-AUC and PR-AUC\n- All models saved to models/\n- Best model (by ROC-AUC) saved as models/best_model.joblib\n- Next: `04_model_evaluation.ipynb`"),
])

with open(os.path.join(BASE, "03_model_training.ipynb"), "w") as f:
    json.dump(nb3, f, indent=2)
print("✅  03_model_training.ipynb")


# ── Notebook 4 ──────────────────────────────────────────────────────────────
nb4 = nb([
    md("# 04 — Model Evaluation & Expected Loss\n\nFull evaluation pipeline:\n- SHAP global + local explanations\n- Expected Loss = PD × LGD × EAD\n- Portfolio-level EL summary\n- Risk segmentation table"),
    code("import os, sys\nimport pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport warnings\nwarnings.filterwarnings('ignore')\nsys.path.insert(0, '..')\nfrom src.explainability import load_xgb_model, load_feature_names, load_sample_data, build_explainer, compute_shap_values, plot_shap_summary, plot_shap_bar\nfrom src.expected_loss import run_expected_loss, single_loan_el, lgd_sensitivity"),
    md("## SHAP Global Importance"),
    code("model     = load_xgb_model()\nfn        = load_feature_names()\nX_sample  = load_sample_data(fn, n=3000)\nexplainer = build_explainer(model)\nshap_vals, _ = compute_shap_values(explainer, X_sample)\nplot_shap_bar(shap_vals, X_sample)\nplt.show()"),
    md("## SHAP Summary (Beeswarm)"),
    code("plot_shap_summary(shap_vals, X_sample)\nplt.show()"),
    md("## Expected Loss — Single Loan Example"),
    code("# Low-risk borrower\nlow_risk = single_loan_el(pd_prob=0.05, loan_amnt=10_000, lgd=0.90)\nprint('LOW RISK:')\nfor k,v in low_risk.items(): print(f'  {k}: {v}')\n\n# High-risk borrower\nhigh_risk = single_loan_el(pd_prob=0.42, loan_amnt=25_000, lgd=0.90)\nprint('\\nHIGH RISK:')\nfor k,v in high_risk.items(): print(f'  {k}: {v}')"),
    md("## LGD Sensitivity Analysis"),
    code("sens = lgd_sensitivity(pd_prob=0.20, ead=15_000)\nprint(sens.to_string(index=False))\n\nsens.plot(x='LGD', y='EL ($)', marker='o', color='#1565C0', figsize=(8,4))\nplt.title('EL Sensitivity to LGD Assumption (PD=20%, Loan=$15,000)', fontweight='bold')\nplt.ylabel('Expected Loss ($)')\nplt.tight_layout()\nplt.show()"),
    md("## Portfolio Expected Loss"),
    code("run_expected_loss()"),
    md("## Summary & Next Steps\n\n### Key Findings\n- XGBoost achieves the highest discrimination (see `reports/model_results.md`)\n- SHAP confirms that **FICO score**, **DTI**, **int_rate**, and **revol_util** are the top drivers\n- Portfolio EL = PD × 0.90 LGD × loan_amnt (unsecured personal loans)\n\n### Dashboard\nLaunch the interactive dashboard:\n```bash\nstreamlit run dashboard/app.py\n```\n\n### Resume Bullets\nOnce you have real metrics, populate your resume bullets from `README.md`."),
])

with open(os.path.join(BASE, "04_model_evaluation.ipynb"), "w") as f:
    json.dump(nb4, f, indent=2)
print("✅  04_model_evaluation.ipynb")

print("\nAll 4 notebooks generated successfully.")
