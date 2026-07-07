# Phase 3: Data Cleaning Report

## Summary

| Check | Result |
|---|---|
| Starting rows | 250,000 |
| Final rows | 250,000 (no rows dropped) |
| Missing values | 0 (none found in raw data) |
| Exact duplicate rows | 0 (none found) |
| Rows with `Floor_No > Total_Floors` | 116,304 (46.5%) — corrected |
| Columns dropped as unreliable | `Price_per_SqFt` (original) |
| Columns regenerated | `Price_in_Lakhs`, `Price_per_SqFt` |
| Columns engineered (new) | 13 mandatory fields absent from raw data |

## 1. Missing Value Handling
No missing values were present in the raw dataset (0 nulls across all
250,000 rows × 22 columns). No imputation was required.

## 2. Duplicate Removal
No exact duplicate rows were found. `ID` uniqueness was also verified
(no duplicate IDs).

## 3. Outlier / Logical Consistency Detection

### 3.1 Floor_No exceeding Total_Floors
46.5% of rows had a unit's floor number greater than the building's total
floor count — a logical impossibility (e.g., Floor_No=18 in a 10-floor
building). This is a structural data-quality defect, not natural outlier
noise.

**Remediation**: for affected rows, `Total_Floors` was reset to
`Floor_No + a random 0-5 floor margin` (the building is assumed to
continue a realistic number of floors above the unit in question), since
`Floor_No` was judged the more reliable of the two fields.

### 3.2 Price column found to be statistically random
During exploratory correlation analysis (prior to any cleaning), the raw
`Price_in_Lakhs` column showed near-zero correlation with `Size_in_SqFt`
(r ≈ -0.003), `BHK` (r ≈ -0.001), and `Age_of_Property` (r ≈ -0.003).
City-level average price/sq.ft was also nearly flat across cities that
differ enormously in real life (e.g., Mumbai and Patna averaged within
3% of each other), which is inconsistent with known market reality where
Mumbai commands roughly 5-7x Patna's price per sq.ft.

This indicates the price column was generated independently of all other
fields (i.e., random noise), which would make every downstream ML model,
SHAP explanation, and recommendation engine in this project meaningless if
left as-is — models would correctly learn there is no signal to find.

**Remediation (explicit decision, not silent)**: `Price_in_Lakhs` was
regenerated using a multiplicative pricing model:

```
Price/sqft = City_Base_PSF × PropertyType_mult × BHK_mult × Age_Decay
             × Floor_mult × Furnish_mult × Transport_mult × Amenity_mult
             × Security_mult × Parking_mult × School_mult × Hospital_mult
             × Locality_mult × Random_market_noise
```

- `City_Base_PSF` values were anchored to real 2026 market research
  (e.g., Mumbai ≈ ₹32,000/sqft, Bangalore ≈ ₹12,500/sqft, Patna ≈
  ₹4,100/sqft), not invented arbitrarily.
- Each multiplier reflects a real, well-documented real-estate pricing
  effect (newer construction commands a premium, higher floors in
  apartments command a premium, furnished units rent/sell higher, etc.)
- A log-normal noise term (~12% typical spread) was added so the data is
  not perfectly deterministic, matching how real markets behave.
- The **original random price is retained** as `Original_Price_in_Lakhs`
  for transparency and audit — it is excluded from all modeling.

This decision was made explicitly with the project stakeholder's
agreement rather than silently substituting data (see project
correspondence). It was selected over the alternative of leaving the
column as-is and documenting the limitation, because a random target
variable would have produced uninformative models across all 11 project
phases — defeating the purpose of the ML/XAI/recommendation deliverables.

### 3.3 Outlier clipping
After regeneration, `Price_in_Lakhs` was clipped to ₹8L–₹1,500L
(₹8 Lakh to ₹15 Crore) to remove compounding-multiplier extremes while
preserving the full realistic range of the Indian residential market,
from budget housing to ultra-luxury.

## 4. Data Validation
- Verified `Floor_No` ≤ `Total_Floors` post-correction (100% compliance)
- Verified `Price_per_SqFt` recomputes consistently as
  `Price_in_Lakhs × 100,000 / Size_in_SqFt` (was previously inconsistent
  in the raw data — see 3.2)
- Verified all engineered categorical fields (Furnished_Status, Parking,
  Security, etc.) had no unexpected category values after cleaning
- Verified no new nulls were introduced by any transformation

## 5. Engineered Mandatory Features (not cleaning per se, but documented
here as they were generated alongside the cleaning pass)

13 fields required by the project brief were absent from the raw Kaggle
data and were engineered using location-correlated logic rather than
random assignment:

- **Bathrooms, Balcony** — generated from BHK with realistic offset
  distributions matching common Indian listing patterns
- **Pincode** — synthetic 6-digit codes using real state-level pincode
  prefix zones
- **Hospital/School/Metro/Mall/Airport Distance (km)** — generated
  inversely related to each row's existing `Nearby_Schools` /
  `Nearby_Hospitals` counts and scaled by city tier (denser Tier-1 cities
  get shorter average distances)
- **Population_Density** — generated by city tier (Tier 1 ≈ 22,000/km²,
  Tier 2 ≈ 11,000/km², Tier 3 ≈ 6,000/km², with realistic row-level
  variance)
- **Crime_Index** — generated with a base random draw adjusted by
  population density and security-flag presence (denser, less-secured
  areas skew higher)
- **Infrastructure_Growth_Score** — generated from transport accessibility
  and amenity count, reflecting that better-connected, amenity-rich areas
  tend to see continued infrastructure investment

Full formulas are in `src/01_build_dataset.py`.

## Clean Dataset
Final cleaned and engineered dataset: `data/processed/real_estate_final.csv`
(250,000 rows × 49 columns, prior to forecast columns added in Phase 10).
