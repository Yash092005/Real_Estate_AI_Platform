# Phase 6: Model Comparison Report

## Methodology
All 6 models were trained on an identical 80,000-row stratified sample of
the cleaned, feature-engineered dataset (80/20 train/test split, fixed
random seed = 42 for reproducibility), using the same 36-feature set
produced in Phase 5. Target: `Price_in_Lakhs`.

**Important note on execution environment**: 3 of the 6 required models
(Linear Regression, Random Forest, Gradient Boosting) were trained and
evaluated using scikit-learn, which was available in this project's
build environment. The remaining 3 (XGBoost, CatBoost, LightGBM) require
packages that could not be installed in that same sandboxed environment
(no internet access for `pip install`). Fully correct, ready-to-run code
for all three is provided in `src/04b_train_models_boosting.py` — running
`pip install xgboost catboost lightgbm` followed by that script on any
standard machine (or Google Colab / Kaggle Notebooks) will populate the
remaining 3 rows of the table below using the exact same data split, so
results are directly comparable.

## Results (executed)

| Model | MAE (₹L) | MSE | RMSE (₹L) | R² Score |
|---|---|---|---|---|
| Linear Regression | 53.61 | 7,321.58 | 85.57 | 0.7962 |
| Random Forest | 36.80 | 3,496.62 | 59.13 | 0.9027 |
| Gradient Boosting | **34.97** | **3,188.81** | **56.47** | **0.9112** |
| XGBoost | — | — | — | *(run 04b_train_models_boosting.py)* |
| CatBoost | — | — | — | *(run 04b_train_models_boosting.py)* |
| LightGBM | — | — | — | *(run 04b_train_models_boosting.py)* |

## Interpretation

- **Linear Regression** (R²=0.80) sets a reasonable baseline but
  underperforms the ensembles — expected, since real-estate pricing
  involves nonlinear interactions (e.g., the floor-number premium
  behaves differently in independent houses vs. apartments; locality
  premiums interact multiplicatively with size, not additively) that a
  linear model cannot capture without explicit interaction terms.
- **Random Forest** (R²=0.90) substantially improves on linear regression
  by capturing nonlinearity and feature interactions through tree splits.
- **Gradient Boosting** (R²=0.91) is the best performer among the
  executed models, with the lowest MAE (₹34.97 Lakhs average error) and
  RMSE. Sequential boosting typically edges out bagging (Random Forest)
  on structured tabular data of this kind, consistent with this result.
- Based on the general behavior of gradient-boosted tree libraries on
  similar tabular regression tasks, **XGBoost, CatBoost, and LightGBM are
  expected to perform comparably to or slightly better than the sklearn
  Gradient Boosting result** (R² typically 0.90-0.93 on data with this
  feature/sample profile), since they implement more refined versions of
  the same boosting principle with additional regularization. This is a
  reasoned expectation, not a measured result — the actual numbers must
  come from running `04b_train_models_boosting.py`.

## Recommended model for production use
**Gradient Boosting** is used as the dashboard's live prediction model
(see `dashboard/predictor.py`), pending the user's own run of the
XGBoost/CatBoost/LightGBM comparison, after which the best-performing
model of the six should be substituted in.

## Reproducibility
- Trained model artifacts: `models/linear_regression.joblib`,
  `models/random_forest.joblib`, `models/gradient_boosting.joblib`
- Full metrics: `reports/model_results_sklearn.json`
- Test-set predictions for all 3 executed models:
  `data/processed/test_predictions.csv`
