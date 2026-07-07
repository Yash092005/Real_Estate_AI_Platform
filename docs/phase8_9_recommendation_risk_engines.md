# Phase 8-9: Recommendation Engine & Risk Assessment Module

## Phase 9: Risk Score Engine

### Risk factors and weights
| Factor | Weight | Rationale |
|---|---|---|
| Crime Index | 30% | Direct safety signal; heaviest weight as it's the most investor-salient risk |
| Market Volatility | 25% | City-level coefficient of variation in price/sqft — captures pricing instability |
| Demand Trend (inverse of Infrastructure Growth) | 25% | Weak infrastructure growth signals weaker future demand |
| Property Age | 20% | Older properties carry higher maintenance/structural risk |

Each factor is min-max normalized to 0-100 before weighting, so no single
factor dominates purely due to its raw numeric scale.

```
Risk_Score = 0.30 × norm(Crime_Index)
           + 0.20 × norm(Age_of_Property)
           + 0.25 × Volatility_Score
           + 0.25 × Demand_Weakness_Score
```

### Risk Categories
- **Low Risk**: score < 35
- **Medium Risk**: 35 ≤ score < 60
- **High Risk**: score ≥ 60

### Resulting distribution (full dataset, 250,000 properties)
| Category | Count | % |
|---|---|---|
| Low Risk | 7,962 | 3.2% |
| Medium Risk | 179,196 | 71.7% |
| High Risk | 62,842 | 25.1% |

The distribution skews toward Medium/High rather than an even three-way
split — this follows directly from the weighting formula: Crime_Index and
Volatility_Score together carry 55% of the weight and both have fairly
wide, roughly uniform underlying distributions (see Phase 4 EDA), so most
properties land in the middle-to-upper range of the composite score
rather than clustering at the low end. This is a property of the
threshold choice (35/60 split points) rather than a flaw — tightening the
Low-Risk threshold (e.g., to 45) would rebalance the categories, and is a
reasonable tuning knob to revisit if Low Risk needs to be a larger,
more usable segment for the dashboard's filtering UI.

## Phase 8: Investment Recommendation Engine

### Inputs
1. **ROI Category** (Low / Medium / High) — derived from `ROI_Score`
   (Rental_Yield_Pct + Expected_Appreciation_1Y_Pct), split into terciles
2. **Risk Category** (from the Risk Score Engine above)
3. **Valuation Status** (Undervalued / Fairly Valued / Overvalued) —
   compares a property's price/sqft to the median for its
   City + BHK + Property_Type peer group; >8% below = Undervalued, >8%
   above = Overvalued

### Decision Rules

```
IF High ROI AND (Low or Medium Risk) AND NOT Overvalued:
    → BUY
ELSE IF Undervalued AND Medium ROI AND NOT High Risk:
    → BUY
ELSE IF Low ROI AND High Risk:
    → SELL
ELSE IF Overvalued AND High Risk:
    → SELL
ELSE:
    → HOLD
```

This mirrors the brief's specification (High ROI + Low Risk + Undervalued
→ BUY; Medium ROI + Medium Risk → HOLD; Low ROI + High Risk → SELL) while
adding the valuation dimension as an additional gate, since a
high-ROI-but-overvalued property is a meaningfully different
recommendation case than a high-ROI-and-fairly-priced one.

### Resulting distribution (full dataset)
| Recommendation | Count | % |
|---|---|---|
| BUY | 56,783 | 22.7% |
| HOLD | 159,955 | 64.0% |
| SELL | 33,262 | 13.3% |

### Validation
Cross-tabulating Risk Category × Recommendation confirms the rules behave
as intended: **zero** BUY recommendations occur at High Risk, and **zero**
SELL recommendations occur outside High Risk — the engine never
contradicts its own risk assessment.

## Limitations & Future Work
- The recommendation engine is rule-based, not learned — this was a
  deliberate choice for **transparency** (every recommendation is fully
  traceable to its inputs), but a learned recommendation model trained on
  realized investment outcomes (e.g., actual 5-year returns) would likely
  capture more nuance than fixed thresholds
- `ROI_Score` sums rental yield and appreciation with equal weight; in
  practice, investors weight these very differently depending on whether
  they want cash flow (yield) or capital growth (appreciation) — a future
  version could let the user set this weighting
- Risk weights (30/25/25/20) were set based on reasoned judgment about
  relative importance, not fitted to a labeled risk outcome dataset
  (none exists for this synthetic-augmented dataset) — a real deployment
  should validate these weights against actual default/distress data
  where available
