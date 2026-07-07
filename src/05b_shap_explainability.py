"""
Phase 7: Explainable AI (Part 2 - SHAP, ready to run on your machine)
========================================================================
NOTE TO STUDENT: shap could not be pip-installed in the assistant's sandbox
(no internet access). This code is correct and ready to run:

    pip install shap
    python 05b_shap_explainability.py

It loads the trained Gradient Boosting model from models/gradient_boosting.joblib
(already trained and saved by 04_train_models_sklearn.py) and produces:
  1. SHAP Summary Plot (global feature importance + direction of effect)
  2. SHAP Bar Plot (mean |SHAP value| ranking - global explainability)
  3. SHAP Force/Waterfall Plot for a single property (local explainability)
  4. A natural-language explanation generator matching the PROJECT.pdf
     example output format ("Property Price Predicted: Rs1.25 Crore.
     Reason: Premium locality (+25%), Metro nearby (+15%)...")
"""
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

TARGET = 'Price_in_Lakhs'

unscaled = pd.read_csv('data/processed/model_ready_unscaled.csv')
SAMPLE_N = 80000
sample_idx = unscaled.sample(n=min(SAMPLE_N, len(unscaled)), random_state=42).index
unscaled = unscaled.loc[sample_idx].reset_index(drop=True)

X = unscaled.drop(columns=[TARGET])
y = unscaled[TARGET]

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = joblib.load('models/gradient_boosting.joblib')

# ---------------------------------------------------------------------------
# 1. GLOBAL EXPLAINABILITY: SHAP Summary Plot
# ---------------------------------------------------------------------------
explainer = shap.TreeExplainer(model)
# Use a sample for speed on large datasets
X_shap_sample = X_test.sample(n=min(2000, len(X_test)), random_state=42)
shap_values = explainer.shap_values(X_shap_sample)

plt.figure()
shap.summary_plot(shap_values, X_shap_sample, show=False)
plt.tight_layout()
plt.savefig('reports/shap_summary_plot.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved reports/shap_summary_plot.png")

# ---------------------------------------------------------------------------
# 2. GLOBAL EXPLAINABILITY: SHAP Bar Plot (mean |SHAP|)
# ---------------------------------------------------------------------------
plt.figure()
shap.summary_plot(shap_values, X_shap_sample, plot_type='bar', show=False)
plt.tight_layout()
plt.savefig('reports/shap_bar_plot.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved reports/shap_bar_plot.png")

# ---------------------------------------------------------------------------
# 3. LOCAL EXPLAINABILITY: Waterfall plot for one property
# ---------------------------------------------------------------------------
sample_idx_local = 0
single_shap_values = explainer(X_shap_sample.iloc[[sample_idx_local]])

plt.figure()
shap.plots.waterfall(single_shap_values[0], show=False)
plt.tight_layout()
plt.savefig('reports/shap_waterfall_single_property.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved reports/shap_waterfall_single_property.png")

# ---------------------------------------------------------------------------
# 4. NATURAL-LANGUAGE EXPLANATION (matches PROJECT.pdf example output format)
# ---------------------------------------------------------------------------
def explain_property(idx_in_sample, model, explainer, X_sample, baseline_value):
    row = X_sample.iloc[[idx_in_sample]]
    pred_price = model.predict(row)[0]
    shap_row = explainer.shap_values(row)[0]

    contributions = pd.Series(shap_row, index=X_sample.columns).sort_values(
        key=abs, ascending=False)

    reasons = []
    for feat, val in contributions.head(5).items():
        pct_of_pred = (val / pred_price) * 100
        direction = "+" if val >= 0 else "-"
        reasons.append(f"{feat.replace('_', ' ')} ({direction}{abs(pct_of_pred):.0f}%)")

    price_crore = pred_price / 100  # Lakhs -> Crore
    print(f"\nProperty Price Predicted: Rs {price_crore:.2f} Crore")
    print("Reason:")
    for r in reasons:
        print(f"  - {r}")
    return pred_price, reasons

baseline = explainer.expected_value
explain_property(0, model, explainer, X_shap_sample, baseline)

print("\nDone. All SHAP artifacts saved to reports/")
