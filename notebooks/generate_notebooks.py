"""
Script to generate the 4 Jupyter notebooks for the credit-risk-analytics project.
Run once: python notebooks/generate_notebooks.py
"""

import hashlib, json, os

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

def _id(src): return hashlib.md5(src.encode()).hexdigest()[:12]
def md(src): return {"cell_type":"markdown","metadata":{},"source":src,"id":_id(src)}
def code(src): return {"cell_type":"code","metadata":{},"source":src,"outputs":[],"execution_count":None,"id":_id(src)}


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
    md("## Summary\n\n- 2.26 million loans, of which about 1.35 million have a known outcome\n- About 20% of completed loans defaulted (roughly 4:1)\n- Many columns above are only filled in after the loan is issued (payments, recoveries, settlement flags), so the pipeline uses application-time columns only\n- Next: `02_feature_engineering.ipynb`"),
])

with open(os.path.join(BASE, "01_data_exploration.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb1, f, indent=2)
print("✅  01_data_exploration.ipynb")


# ── Notebook 2 ──────────────────────────────────────────────────────────────
nb2 = nb([
    md("# 02 — Feature Engineering\n\nThis notebook covers:\n- Running the preprocessing pipeline\n- Derived features (FICO bands, DTI bands, loan-to-income)\n- EDA charts (default rate by segment)\n- Correlation heatmap"),
    code("import os, sys\nimport pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nimport warnings\nwarnings.filterwarnings('ignore')\nsns.set_theme(style='darkgrid')\n\nsys.path.insert(0, '..')\nfrom src.data_preprocessing import run_preprocessing\nfrom src.feature_engineering import add_model_features, add_bands, generate_all_eda_charts"),
    md("## Run Preprocessing Pipeline"),
    code("df = run_preprocessing()  # saves data/loan_clean.csv\nprint(df.shape)"),
    md("## Add Derived Features"),
    code("df = add_bands(add_model_features(df))\nprint('Model features: fico_avg, loan_to_income, emp_length_missing')\nprint('Chart-only bands: fico_band, dti_band, income_band')"),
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
    md("## Summary\n\n- Compare the bands above: default rate falls as FICO rises and climbs with DTI\n- Bands are for charts only; the model uses the underlying numbers\n- Next: `03_model_training.ipynb`"),
])

with open(os.path.join(BASE, "02_feature_engineering.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb2, f, indent=2)
print("✅  02_feature_engineering.ipynb")


# ── Notebook 3 ──────────────────────────────────────────────────────────────
nb3 = nb([
    md("# 03 — Model Training\n\nTrains four credit risk models:\n1. Logistic Regression\n2. Decision Tree\n3. Random Forest\n4. XGBoost\n\nRun notebook 02 and `python src/feature_engineering.py` first."),
    code("import os, sys\nsys.path.insert(0, '..')\nfrom src.train import run_training\n\ntrained_models, results, X_test, y_test = run_training()"),
    md("## View Results"),
    code("import pandas as pd\nres_df = pd.DataFrame(results)[['model','roc_auc_train','roc_auc_val','roc_auc','pr_auc','f1_opt','brier','mean_predicted_pd','actual_default_rate']]\nres_df = res_df.sort_values('roc_auc_val', ascending=False).reset_index(drop=True)\nprint(res_df.to_string(index=False))"),
    md("## Why Accuracy is Misleading"),
    code("# Accuracy of a model that predicts 'no default' for everyone:\nprint(f'Naive accuracy (predict all 0): {(y_test==0).mean():.1%}')\nprint('This is why we use ROC-AUC and PR-AUC as primary metrics.')"),
    md("## Why the models are not re-weighted\n\nOptions such as `class_weight='balanced'` barely change how borrowers are ranked, but they inflate predicted probabilities. Expected Loss needs `mean_predicted_pd` to match `actual_default_rate` in the table above."),
    md("## Summary\n- A small gap between train and test ROC-AUC means little overfitting\n- All models saved to models/\n- Best model (by validation ROC-AUC) saved as models/best_model.joblib\n- Next: `04_model_evaluation.ipynb`"),
])

with open(os.path.join(BASE, "03_model_training.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb3, f, indent=2)
print("✅  03_model_training.ipynb")


# ── Notebook 4 ──────────────────────────────────────────────────────────────
nb4 = nb([
    md("# 04 — Model Evaluation & Expected Loss\n\nFull evaluation pipeline:\n- SHAP global + local explanations\n- Expected Loss = PD × LGD × EAD\n- Portfolio-level EL summary\n- Risk segmentation table"),
    code("import os, sys\nimport pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport warnings\nwarnings.filterwarnings('ignore')\nsys.path.insert(0, '..')\nfrom IPython.display import Image, display\nfrom src.predict import load_model\nfrom src.explainability import load_sample_data, build_explainer, compute_shap_values, plot_shap_summary, plot_shap_bar\nfrom src.expected_loss import run_expected_loss, single_loan_el, lgd_sensitivity"),
    md("## SHAP Global Importance"),
    code("model     = load_model()\nX_sample  = load_sample_data(n=3000)\nshap_vals = compute_shap_values(build_explainer(model), model, X_sample)\nplot_shap_bar(shap_vals)\ndisplay(Image('../reports/figures/shap_bar.png'))"),
    md("## SHAP Summary (Beeswarm)"),
    code("plot_shap_summary(shap_vals, X_sample)\ndisplay(Image('../reports/figures/shap_summary.png'))"),
    md("## Expected Loss — Single Loan Example"),
    code("# Low-risk borrower\nlow_risk = single_loan_el(pd_prob=0.05, loan_amnt=10_000)\nprint('LOW RISK:')\nfor k,v in low_risk.items(): print(f'  {k}: {v}')\n\n# High-risk borrower\nhigh_risk = single_loan_el(pd_prob=0.42, loan_amnt=25_000)\nprint('\\nHIGH RISK:')\nfor k,v in high_risk.items(): print(f'  {k}: {v}')"),
    md("## LGD Sensitivity Analysis"),
    code("sens = lgd_sensitivity(pd_prob=0.20, loan_amnt=15_000)\nprint(sens.to_string(index=False))\n\nsens.plot(x='LGD', y='EL ($)', marker='o', color='#1565C0', figsize=(8,4))\nplt.title('EL Sensitivity to LGD Assumption (PD=20%, Loan=$15,000)', fontweight='bold')\nplt.ylabel('Expected Loss ($)')\nplt.tight_layout()\nplt.show()"),
    md("## Portfolio Expected Loss"),
    code("portfolio = run_expected_loss()"),
    md("## Summary\n\nSee `reports/model_results.md` for the full results.\n\n### Dashboard\nLaunch the interactive dashboard:\n```bash\nstreamlit run dashboard/app.py\n```"),
])

with open(os.path.join(BASE, "04_model_evaluation.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb4, f, indent=2)
print("✅  04_model_evaluation.ipynb")

print("\nAll 4 notebooks generated successfully.")
