# Phase 5: Feature Engineering Report

## 1. Encoding

### Label Encoding (binary fields)
`Parking_Space`, `Security` — mapped Yes/No to 1/0.

### Ordinal Encoding (label encoding with explicit, meaningful order)
- `Furnished_Status`: Unfurnished=0, Semi-furnished=1, Furnished=2
- `Public_Transport_Accessibility`: Low=0, Medium=1, High=2
- `Availability_Status`: Under_Construction=0, Ready_to_Move=1

These are ordinal rather than nominal, so label encoding (rather than
one-hot) correctly preserves the natural ranking for tree-based models and
avoids unnecessary dimensionality.

### One-Hot Encoding (low-cardinality nominal fields)
`Property_Type` (3 categories), `Facing` (4 categories), `Owner_Type`
(3 categories) — one-hot encoded with `drop_first=True` to avoid the
dummy-variable trap for the linear model.

### Target (Mean) Encoding (high-cardinality nominal fields)
`City` (42 unique values) and `State` (20 unique values) were encoded
using smoothed target-mean encoding rather than one-hot encoding. One-hot
encoding `City` alone would add 41 sparse columns for marginal benefit;
target encoding compresses each city/state into a single, informative
numeric value (a smoothed average of `Price_in_Lakhs` for that city,
shrunk toward the global mean for low-count categories to avoid
overfitting on rare cities). This is standard practice for high-cardinality
location fields in real-estate pricing models.

### Free-text field
`Amenities` (comma-separated list) was converted into a single numeric
`Amenity_Count` feature, since the specific amenity names carry far less
signal than the *number* of amenities offered.

## 2. Scaling
- **StandardScaler** applied to all numeric features for the Linear
  Regression model (scale-sensitive)
- **No scaling** applied for tree-based models (Random Forest, Gradient
  Boosting, XGBoost, CatBoost, LightGBM), since tree splits are invariant
  to monotonic feature scaling — applying scaling there would add
  computation with no benefit

Both representations are saved separately
(`model_ready_scaled.csv` / `model_ready_unscaled.csv`) so each model
trains on the representation appropriate to it.

## 3. Feature Selection

### 3.1 Leakage removal
Several columns were excluded from the price-prediction feature set
because they are mathematically derived *from* price (and would leak the
target):
- `Price_per_SqFt` (= Price ÷ Size — direct leakage)
- `Expected_Price_per_SqFt`, `Valuation_Gap_Pct`, `Valuation_Status`
  (computed by comparing actual price to a locality benchmark)
- `Estimated_Monthly_Rent`, `ROI_Score`, `ROI_Category` (computed using
  price directly)
- `Original_Price_in_Lakhs` (the discarded random price, kept only for
  audit purposes)

### 3.2 Circular-logic removal
`Risk_Category` and `Recommendation` were also excluded from the
price-prediction feature set. Although not literally computed from price,
including a downstream business-rule *output* as a price *predictor* would
be circular: the recommendation engine itself partially depends on
appreciation/yield signals that are conceptually entangled with price.
`Risk_Score` itself (the underlying composite, not the categorical label)
was retained, since it reflects genuinely independent inputs (crime, age,
volatility, demand) that legitimately help explain price variation.

### 3.3 Correlation-based redundancy removal
Pairwise correlation analysis surfaced three pairs of fields with
correlation > 0.85:

| Feature A | Feature B | Correlation | Action |
|---|---|---|---|
| Year_Built | Age_of_Property | 1.00 | Dropped Year_Built (pure duplicate; Age retained as more directly interpretable) |
| Infrastructure_Growth_Score | Demand_Weakness_Score | 1.00 | Dropped Demand_Weakness_Score (defined as 100 − Infrastructure_Growth_Score; pure duplicate) |
| Population_Density | City_Tier | 0.91 (and both highly entangled with City) | Dropped both; `City` (via target encoding) retains the full granular signal, since Population_Density and City_Tier were themselves generated as functions of City during data construction |

BHK, Bathrooms, and Balcony also correlate strongly with each other
(0.86-0.95), which reflects genuine real-world structure (bigger homes
have more bathrooms and balconies) rather than a data artifact — all
three were retained, as tree-based models handle correlated features
gracefully and each carries slightly different information.

### 3.4 Tree-based feature importance
A Random Forest was fit on a 60,000-row sample purely to rank features by
importance ahead of final model training. Initial finding: location
(`City_TargetEnc`) and `Size_in_SqFt` dominate, consistent with how Indian
real estate is known to price overwhelmingly on location and size, with
amenities and configuration as secondary factors. Full ranking in
`reports/feature_importance_initial.csv`.

## Final Feature Set
36 features after encoding (see `data/processed/model_ready_unscaled.csv`
for the exact column list), spanning location (2), structural (8),
proximity (5), economic/risk (4), and amenity/categorical (17) groups.
