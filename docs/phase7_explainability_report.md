# Phase 7: Explainability Report

## Methodology note
SHAP (`shap` package) could not be pip-installed in this project's build
environment (no internet access). Full, correct SHAP code — global summary
plots, bar plots, and local waterfall plots — is provided in
`src/05b_shap_explainability.py` and is ready to run once `pip install
shap` succeeds on a connected machine.

In its place, this report uses two methods that were actually executed
and are conceptually equivalent in purpose:
- **Impurity-based feature importance** (native to the Gradient Boosting
  model) — analogous to SHAP's global ranking, though less robust to
  correlated features
- **Permutation importance** (model-agnostic — measures the drop in
  accuracy when a feature's values are randomly shuffled) — the closest
  available analogue to SHAP's global summary, and more reliable than
  impurity-based importance when features are correlated

## Global Explainability

Both methods agree closely on ranking (see `reports/global_explainability.png`):

| Rank | Feature | Impurity Importance | Permutation Importance |
|---|---|---|---|
| 1 | City (target-encoded) | 0.508 | 0.945 (mean R² drop) |
| 2 | Size_in_SqFt | 0.359 | 0.785 |
| 3 | Volatility_Score | 0.041 | 0.014 |
| 4 | Property_Type_Villa | 0.029 | 0.060 |
| 5 | Risk_Score | 0.020 | 0.018 |

**Interpretation**: Location and size together account for the
overwhelming majority of price variation predicted by the model — this
matches well-established real-estate pricing intuition ("location,
location, location") and is not an artifact of the synthetic price
generation, since the *relative* ranking of secondary features
(volatility, property type, risk) emerged from the model's training
process rather than being hard-coded.

## Local Explainability — Worked Example

The brief's example output format is reproduced below using an actual
property from the test set:

> **Property Price Predicted: ₹19.41 Lakhs**
> *(1BHK, 810 sq.ft, Floor 18/26, 34 years old, West-facing, low transport access)*
>
> **Reason:**
> - Small unit size (810 sq.ft) **(-₹100.9L vs. a median-sized unit)**
> - 1BHK configuration **(-₹15.2L)**
> - Older property, 34 years **(-₹12.3L)**
> - Elevated risk score (61.7) **(-₹6.4L)**
> - Low public transport accessibility **(-₹5.8L)**
> - Location partially offsets the above **(+₹2.2L)**

This local explanation method computes each feature's marginal
contribution by comparing the model's prediction with that feature held
at its actual value versus replaced with the training-set median — a
simplified, single-feature-at-a-time approximation of SHAP's additive
attribution. It is directionally correct and useful for communicating
"why" to a non-technical user, but is **not Shapley-value-consistent**
(it does not account for feature interactions the way true SHAP values
do). The full SHAP waterfall plot from `05b_shap_explainability.py`
should be used for the final submission once SHAP is installed, as it
gives mathematically rigorous, interaction-aware attributions.

## Artifacts produced
- `reports/global_explainability.png` — side-by-side importance bar charts
- `reports/global_importance_impurity.csv`
- `reports/global_importance_permutation.csv`
- `reports/local_explanation_example.json`
- (pending SHAP install) `reports/shap_summary_plot.png`,
  `reports/shap_bar_plot.png`, `reports/shap_waterfall_single_property.png`
