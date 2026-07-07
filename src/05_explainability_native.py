"""
Phase 7: Explainable AI (native sklearn methods)
"""
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.inspection import permutation_importance

BASE_DIR = Path(__file__).resolve().parent.parent

unscaled = pd.read_csv(BASE_DIR / 'data/processed/model_ready_unscaled.csv')
TARGET = 'Price_in_Lakhs'
SAMPLE_N = 80000
sample_idx = unscaled.sample(n=SAMPLE_N, random_state=42).index
unscaled = unscaled.loc[sample_idx].reset_index(drop=True)

X = unscaled.drop(columns=[TARGET])
y = unscaled[TARGET]

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

gb = joblib.load(BASE_DIR / 'models/gradient_boosting.joblib')

impurity_importance = pd.DataFrame({'feature':X.columns,'importance':gb.feature_importances_}
                                   ).sort_values('importance',ascending=False)
print("Top 10 features:")
print(impurity_importance.head(10).to_string(index=False))

print("Computing permutation importance...")
perm_result = permutation_importance(gb, X_test.sample(n=4000,random_state=42),
    y_test.loc[X_test.sample(n=4000,random_state=42).index], n_repeats=5, random_state=42, n_jobs=-1)
perm_importance = pd.DataFrame({'feature':X.columns,'importance_mean':perm_result.importances_mean,
                                 'importance_std':perm_result.importances_std}
                               ).sort_values('importance_mean',ascending=False)

fig,axes = plt.subplots(1,2,figsize=(14,6))
top_n = 12
axes[0].barh(impurity_importance['feature'].head(top_n)[::-1],
             impurity_importance['importance'].head(top_n)[::-1],color='#2563eb')
axes[0].set_title('Impurity-Based Feature Importance')
axes[1].barh(perm_importance['feature'].head(top_n)[::-1],
             perm_importance['importance_mean'].head(top_n)[::-1],color='#16a34a')
axes[1].set_title('Permutation Importance')
plt.tight_layout()
plt.savefig(BASE_DIR / 'reports/global_explainability.png', dpi=130)
plt.close()
print("Saved global_explainability.png")

impurity_importance.to_csv(BASE_DIR / 'reports/global_importance_impurity.csv', index=False)
perm_importance.to_csv(BASE_DIR / 'reports/global_importance_permutation.csv', index=False)
print("Done.")
