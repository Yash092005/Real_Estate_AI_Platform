"""
Phase 6: Machine Learning Model Development (Part 1 - sklearn models)
"""
import pandas as pd
import numpy as np
import json
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent

unscaled = pd.read_csv(BASE_DIR / 'data/processed/model_ready_unscaled.csv')
scaled   = pd.read_csv(BASE_DIR / 'data/processed/model_ready_scaled.csv')

TARGET = 'Price_in_Lakhs'
SAMPLE_N = 80000
sample_idx = unscaled.sample(n=SAMPLE_N, random_state=42).index
unscaled = unscaled.loc[sample_idx].reset_index(drop=True)
scaled   = scaled.loc[sample_idx].reset_index(drop=True)

X_tree   = unscaled.drop(columns=[TARGET])
y        = unscaled[TARGET]
X_linear = scaled.drop(columns=[TARGET])

X_tree_train, X_tree_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X_tree, y, X_tree.index, test_size=0.2, random_state=42)
X_linear_train = X_linear.loc[idx_train]
X_linear_test  = X_linear.loc[idx_test]

print(f"Train: {len(X_tree_train):,}  Test: {len(X_tree_test):,}")

results = {}

def evaluate(name, y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)
    results[name] = {'MAE': round(mae,3), 'MSE': round(mse,3),
                     'RMSE': round(rmse,3), 'R2': round(r2,4)}
    print(f"\n{name}:  MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.4f}")

# Model 1: Linear Regression
lr = LinearRegression()
lr.fit(X_linear_train, y_train)
evaluate('Linear Regression', y_test, lr.predict(X_linear_test))
joblib.dump(lr, BASE_DIR / 'models/linear_regression.joblib')

# Model 2: Random Forest
rf = RandomForestRegressor(n_estimators=100, max_depth=14,
                            min_samples_leaf=3, random_state=42, n_jobs=-1)
rf.fit(X_tree_train, y_train)
evaluate('Random Forest', y_test, rf.predict(X_tree_test))
joblib.dump(rf, BASE_DIR / 'models/random_forest.joblib')

# Model 6: Gradient Boosting
gb = GradientBoostingRegressor(n_estimators=100, max_depth=4,
                                learning_rate=0.1, subsample=0.8, random_state=42)
gb.fit(X_tree_train, y_train)
pred_gb = gb.predict(X_tree_test)
evaluate('Gradient Boosting', y_test, pred_gb)
joblib.dump(gb, BASE_DIR / 'models/gradient_boosting.joblib')

with open(BASE_DIR / 'reports/model_results_sklearn.json', 'w') as f:
    json.dump(results, f, indent=2)

X_tree_test.assign(actual=y_test.values, pred_gb=pred_gb).to_csv(
    BASE_DIR / 'data/processed/test_predictions.csv', index=False)

print("\nSUMMARY:")
print(pd.DataFrame(results).T)
print("\nModels saved to models/ folder.")
