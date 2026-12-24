"""
run_pipeline.py
===============
One-click runner for the full Credit Risk Analytics pipeline.

Steps:
  1. Data Preprocessing   → data/loan_clean.csv
  2. Feature Engineering  → data/loan_features.csv + EDA charts
  3. Model Training       → models/*.joblib + data/loan_test.csv
  4. SHAP Explainability  → reports/figures/shap_*.png
  5. Expected Loss        → Portfolio EL table + reports/figures/el_*.png
  6. Report               → results in README.md + reports/model_results.md

Usage:
    python run_pipeline.py [--quick]

    --quick : Uses a random 100k completed loans (faster; does not update README.md)

After this completes, launch the dashboard:
    streamlit run dashboard/app.py
"""

import sys
import os
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

QUICK = "--quick" in sys.argv
SAMPLE_SIZE = 100_000 if QUICK else None

banner = "=" * 55

def step(n, total, title):
    print(f"\n{banner}")
    print(f"  Step {n}/{total} — {title}")
    print(banner)

def elapsed(t0):
    s = time.time() - t0
    return f"{int(s//60)}m {int(s%60)}s"


if __name__ == "__main__":
    print(banner)
    print("  Credit Risk Analytics — Full Pipeline")
    if QUICK:
        print("  Mode: QUICK (random 100k loans) — use without --quick for full dataset")
    print(banner)

    t_total = time.time()

    # ── Check dataset ──────────────────────────────
    data_path = os.path.join(BASE_DIR, "data", "loan.csv")
    if not os.path.exists(data_path):
        print(f"\n❌  Dataset not found at: {data_path}")
        print("    Run first:  python download_dataset.py")
        sys.exit(1)
    print(f"\n✅  Dataset found: {data_path}")

    # ── Step 1: Preprocessing ──────────────────────
    step(1, 6, "Data Preprocessing")
    t = time.time()
    from src.data_preprocessing import run_preprocessing
    run_preprocessing(sample_size=SAMPLE_SIZE)
    print(f"    ⏱  {elapsed(t)}")

    # ── Step 2: Feature Engineering ───────────────
    step(2, 6, "Feature Engineering & EDA")
    t = time.time()
    from src.feature_engineering import run_feature_engineering
    run_feature_engineering()
    print(f"    ⏱  {elapsed(t)}")

    # ── Step 3: Model Training ─────────────────────
    step(3, 6, "Model Training (LR / DT / RF / XGBoost)")
    t = time.time()
    from src.train import run_training
    trained_models, results, X_test, y_test = run_training()
    print(f"    ⏱  {elapsed(t)}")

    # Print quick summary
    print("\n  📊  Results summary:")
    for r in sorted(results, key=lambda x: x["roc_auc"], reverse=True):
        print(f"      {r['model']:22s}  ROC-AUC={r['roc_auc']:.4f}  PR-AUC={r['pr_auc']:.4f}  F1={r['f1_opt']:.4f}")

    # ── Step 4: SHAP ───────────────────────────────
    step(4, 6, "SHAP Explainability")
    t = time.time()
    from src.explainability import run_explainability
    run_explainability()
    print(f"    ⏱  {elapsed(t)}")

    # ── Step 5: Expected Loss ──────────────────────
    step(5, 6, "Expected Loss Engine")
    t = time.time()
    from src.expected_loss import run_expected_loss
    run_expected_loss()
    print(f"    ⏱  {elapsed(t)}")

    # ── Step 6: Report ─────────────────────────────
    step(6, 6, "Results Report")
    if QUICK:
        print("    Skipped in quick mode, so README.md keeps the full-dataset results")
    else:
        from src.report import run_report
        run_report()

    # ── Done ───────────────────────────────────────
    print(f"\n{banner}")
    print(f"  ✅  Pipeline complete in {elapsed(t_total)}")
    print(banner)
    print("  📊  EDA charts    → reports/figures/")
    print("  💾  Models        → models/")
    print("\n  🚀  Launch dashboard:")
    print("      streamlit run dashboard/app.py\n")
