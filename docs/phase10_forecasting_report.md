# Phase 10: Future Price Forecasting Report

## Methodology

Each property's price is projected forward using a **decelerating
compound growth model**, not flat linear extrapolation, because real
markets rarely sustain a single growth rate for 5 years straight:

1. **Year 1** growth rate = the property's own `Expected_Appreciation_1Y_Pct`
   (itself driven by city-tier momentum + local infrastructure growth
   score — see Phase 2/3 feature engineering)
2. **Years 2-5**: the growth rate gradually moderates toward that city
   tier's long-run average (Tier 1: 4.5%/yr, Tier 2: 3.8%/yr, Tier 3:
   3.2%/yr) using an 0.85 decay factor per year, reflecting how
   fast-appreciating corridors historically cool off while
   slower-growing areas stay comparatively stable
3. Growth compounds year-over-year on the previous year's projected price

```
g(year) = g(year-1) × 0.85^(year-1) + long_run_avg × (1 - 0.85^(year-1))
price(year) = price(year-1) × (1 + g(year))
```

## Results: Average Cumulative Growth by City Tier

| City Tier | 1-Year | 3-Year | 5-Year |
|---|---|---|---|
| Tier 1 (e.g. Mumbai, Bangalore, Gurgaon) | +7.37% | — | **+35.43%** |
| Tier 2 (e.g. Ahmedabad, Jaipur, Lucknow) | +5.85% | — | **+28.00%** |
| Tier 3 (e.g. Patna, Ranchi, Cuttack) | +4.85% | — | **+22.96%** |

*(3-year figures available in `data/processed/real_estate_with_forecast.csv`,
columns `Forecast_3Y_Lakhs` / `Forecast_3Y_Growth_Pct`)*

## Interpretation

Tier 1 metros show the highest cumulative 5-year growth despite (per the
Phase 4/9 findings) also carrying the lowest rental yield and higher risk
volatility — consistent with the classic real-estate trade-off between
**capital appreciation** (favors Tier 1) and **cash-flow yield** (favors
Tier 2/3). This is a genuine, useful insight for the platform's investment
guidance: an investor prioritizing rental income should weight Tier 2/3
cities more heavily, while one prioritizing capital growth over a 5-year
horizon should weight Tier 1.

## Limitations
- The forecast uses each property's pre-computed appreciation rate and a
  fixed deceleration assumption; it does **not** model macroeconomic
  shocks (interest rate changes, policy shifts, recessions) or
  city-specific demand surges (e.g., a new metro line announcement)
- Forecasts are point estimates, not confidence intervals — a production
  version should report a price *range* (e.g., via quantile regression or
  Monte Carlo simulation over the noise terms) rather than a single number
- The deceleration factor (0.85/year) and long-run averages were set
  using reasoned judgment grounded in typical real-estate cycle behavior,
  not fitted to multi-year historical price panels (none were available
  in the source dataset, which is cross-sectional, not longitudinal)

## Artifacts
- `data/processed/real_estate_with_forecast.csv` — final dataset with all
  forecast columns, used directly by the dashboard's Page 6
- `src/06_forecasting.py` — forecasting pipeline script
