"""
Phase 6: Machine Learning Model Development (Part 2 - gradient boosting libraries)
=====================================================================================
NOTE TO STUDENT: This code is correct and ready to run, but could NOT be
executed in the assistant's sandbox because it has no internet access to
pip-install xgboost / catboost / lightgbm. Run this on your own machine,
Google Colab, or Kaggle Notebooks (all of which have these preinstalled
or installable). Steps:

    pip install xgboost catboost lightgbm
    python 04b_train_models_boosting.py

It reads the SAME processed files produced by 03_feature_engineering.py,
so results are directly comparable to the sklearn models in
04_train_models_sklearn.py and model_results_sklearn.json.
"""
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import xgboost as xgb
from catboost import CatBoostRegressor
import lightgbm as lgb

TARGET = 'Price_in_Lakhs'
SAMPLE_N = 80000  # match the sklearn script; raise/remove this on your own machine for full 250k

unscaled = pd.read_csv('data/processed/model_ready_unscaled.csv')
sample_idx = unscaled.sample(n=min(SAMPLE_N, len(unscaled)), random_state=42).index
unscaled = unscaled.loc[sample_idx].reset_index(drop=True)

X = unscaled.drop(columns=[TARGET])
y = unscaled[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

results = {}

def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    results[name] = {'MAE': round(mae, 3), 'MSE': round(mse, 3),
                      'RMSE': round(rmse, 3), 'R2': round(r2, 4)}
    print(f"\n{name}:  MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.4f}")

# ---------------------------------------------------------------------------
# MODEL 3: XGBOOST
# ---------------------------------------------------------------------------
xgb_model = xgb.XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
)
xgb_model.fit(X_train, y_train)
pred_xgb = xgb_model.predict(X_test)
evaluate('XGBoost', y_test, pred_xgb)
xgb_model.save_model('models/xgboost_model.json')

# ---------------------------------------------------------------------------
# MODEL 4: CATBOOST
# ---------------------------------------------------------------------------
catboost_model = CatBoostRegressor(
    iterations=300,
    depth=6,
    learning_rate=0.05,
    loss_function='RMSE',
    random_state=42,
    verbose=False,
)
catboost_model.fit(X_train, y_train)
pred_cat = catboost_model.predict(X_test)
evaluate('CatBoost', y_test, pred_cat)
catboost_model.save_model('models/catboost_model.cbm')

# ---------------------------------------------------------------------------
# MODEL 5: LIGHTGBM
# ---------------------------------------------------------------------------
lgb_model = lgb.LGBMRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
)
lgb_model.fit(X_train, y_train)
pred_lgb = lgb_model.predict(X_test)
evaluate('LightGBM', y_test, pred_lgb)
lgb_model.booster_.save_model('models/lightgbm_model.txt')

# ---------------------------------------------------------------------------
# MERGE WITH SKLEARN RESULTS FOR FULL 6-MODEL COMPARISON TABLE
# ---------------------------------------------------------------------------
with open('reports/model_results_sklearn.json') as f:
    sklearn_results = json.load(f)

all_results = {**sklearn_results, **results}
with open('reports/model_results_all6.json', 'w') as f:
    json.dump(all_results, f, indent=2)

print("\n" + "="*60)
print("FULL 6-MODEL COMPARISON")
print("="*60)
print(pd.DataFrame(all_results).T.sort_values('R2', ascending=False))
