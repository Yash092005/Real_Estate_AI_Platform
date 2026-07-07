# Phase 1: Requirement Analysis

## 1. Problem Statement

The Indian real estate market generates enormous volumes of property data
every day, yet most buyers, investors, and brokers still rely on
gut-feeling and fragmented local knowledge to decide whether a property is
fairly priced, worth buying, or worth avoiding. Specifically, market
participants struggle to answer five questions with any rigor:

1. Is a given property overpriced or underpriced relative to its locality?
2. What is its realistic price trajectory over the next 1, 3, and 5 years?
3. How risky is this property as an investment (crime, volatility, demand)?
4. What is its expected rental yield and overall return on investment?
5. Which localities/cities currently offer the best risk-adjusted
   investment opportunities?

This project addresses these questions by building a single, integrated AI
platform that predicts prices, scores risk, forecasts appreciation, and
issues transparent Buy/Hold/Sell recommendations — all explainable via
SHAP-style feature attribution rather than presented as an unexplained
black box.

## 2. Scope Document

### In Scope
- Data cleaning and feature engineering on a 250,000-row Indian housing
  dataset spanning 20 states and 42 cities
- Price prediction via 6 regression models (Linear Regression, Random
  Forest, XGBoost, CatBoost, LightGBM, Gradient Boosting)
- Explainable AI layer (global + local feature attribution)
- Rule-based Investment Recommendation Engine (BUY / HOLD / SELL)
- Rule-based Risk Score Engine (0-100, three categories)
- Future price forecasting (1Y / 3Y / 5Y) per property
- A 12-page interactive Streamlit dashboard (9 mandatory + 3 bonus pages)
- Bonus: rule-based AI chat assistant, CSV batch analyzer, automated
  property ranking system

### Out of Scope
- Real-time data ingestion from live listing sites (Housing.com,
  MagicBricks, 99acres APIs) — the platform works on a static, periodically
  refreshed dataset
- Legal/title verification of properties
- Mortgage/loan eligibility or affordability calculations
- Property image analysis (computer vision on listing photos)
- Multi-currency / international property support

### Assumptions
- The dataset's structural fields (city, state, locality, BHK, amenities,
  furnishing, etc.) reflect realistic Indian housing market patterns
- Where source data lacked certain mandatory fields (crime index,
  infrastructure score, population density, facility distances), these
  were engineered using location-correlated statistical models grounded in
  published 2026 market research rather than collected from live sources
  — documented fully in the Data Cleaning Report
- "Investment quality" is approximated through rental yield, expected
  appreciation, and risk score; it does not account for individual investor
  risk tolerance, financing costs, or tax treatment

## 3. Requirement Analysis Report

### Functional Requirements
| ID | Requirement | Deliverable Phase |
|----|---|---|
| FR1 | System shall predict property price from user-supplied attributes | Phase 6 |
| FR2 | System shall flag a property as Undervalued / Fairly Valued / Overvalued | Phase 8 |
| FR3 | System shall output a 0-100 risk score and Low/Medium/High category | Phase 9 |
| FR4 | System shall recommend BUY / HOLD / SELL with stated rationale | Phase 8 |
| FR5 | System shall explain individual predictions via feature attribution | Phase 7 |
| FR6 | System shall forecast price at 1, 3, and 5-year horizons | Phase 10 |
| FR7 | System shall present all of the above through an interactive dashboard | Phase 11 |
| FR8 | System shall allow comparison of two properties side-by-side | Phase 11 (Page 8) |
| FR9 | System shall rank top-N properties by composite investment quality | Bonus |
| FR10 | System shall accept a CSV of properties and batch-analyze them | Bonus |

### Non-Functional Requirements
- **Performance**: dashboard interactions should respond within ~2 seconds
  for cached data; new property predictions within ~1 second
- **Usability**: no ML or statistics background required to use the
  dashboard; results stated in plain language alongside numeric scores
- **Transparency**: every BUY/HOLD/SELL and every risk category must be
  traceable to its underlying rule and feature inputs
- **Reproducibility**: all data transformations are scripted (not manual),
  versioned, and re-runnable end-to-end from raw CSV to final dashboard

### Data Requirements
Minimum 15,000 records (brief requirement) — actual dataset used: 250,000
records sourced from a public Kaggle Indian housing dataset, combined with
engineered features for facility distances, crime index, infrastructure
growth score, and population density (see Data Dictionary,
`docs/data_dictionary.md`).
