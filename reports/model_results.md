# Model Performance Results

> Generated automatically by `src/train.py`

> ⚠️ Note: Accuracy is not reported — it is misleading for imbalanced credit risk datasets (~18% default rate). Primary metrics are ROC-AUC and PR-AUC.

## Summary Table

| Model | ROC-AUC | PR-AUC | F1 (opt) | Precision | Recall | Brier |
|-------|---------|--------|----------|-----------|--------|-------|
| Logistic Regression | 0.7852 | 0.5779 | 0.5106 | 0.4424 | 0.6036 | 0.1787 |
| XGBoost | 0.7821 | 0.5741 | 0.5048 | 0.4212 | 0.6297 | 0.1610 |
| Random Forest | 0.7807 | 0.5486 | 0.5090 | 0.4830 | 0.5381 | 0.1820 |
| Decision Tree | 0.7677 | 0.5459 | 0.4946 | 0.4233 | 0.5949 | 0.1845 |

## Notes

- **F1 (opt)**: F1 at the threshold that maximises F1 on the test set.
- **Brier Score**: Calibration metric; lower is better.
- **Best model** (highest ROC-AUC) is saved as `models/best_model.joblib`.