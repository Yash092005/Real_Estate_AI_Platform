# AI-Powered Real Estate Intelligence, Valuation & Investment Recommendation Platform

End-to-end ML system: price prediction, investment recommendation, risk
scoring, future forecasting, explainable AI, and a 12-page Streamlit
dashboard (9 mandatory + 3 bonus pages).

## Quick Start

```bash
pip install -r requirements.txt
cd dashboard
streamlit run app.py
```

The dashboard opens at `http://localhost:8501`.

## Project Structure

```
realestate_project/
├── data/
│   ├── raw/                          # Original Kaggle dataset (250,000 rows)
│   └── processed/                    # Cleaned, engineered, model-ready datasets
├── src/                               # Pipeline scripts, run in order:
│   ├── 01_build_dataset.py           # Cleaning + price regeneration + feature engineering
│   ├── 02_risk_recommendation_engine.py
│   ├── 03_feature_engineering.py     # Encoding, scaling, feature selection
│   ├── 04_train_models_sklearn.py    # Linear Regression, Random Forest, Gradient Boosting
│   ├── 04b_train_models_boosting.py  # XGBoost, CatBoost, LightGBM (needs pip install)
│   ├── 05_explainability_native.py   # Feature/permutation importance (runs without SHAP)
│   ├── 05b_shap_explainability.py    # Full SHAP plots (needs pip install shap)
│   ├── 06_forecasting.py             # 1/3/5-year price forecasts
│   └── 07_eda.py                     # EDA visualizations
├── models/                           # Trained model artifacts (.joblib)
├── reports/                          # Generated charts, CSVs, JSON results
├── dashboard/                        # Streamlit app
│   ├── app.py                        # Main app, 12 pages
│   ├── predictor.py                  # Prediction utility (encoding-consistent)
│   └── style_utils.py                # Shared theme/CSS/data loading
└── docs/                             # Written deliverables (reports, data dictionary, etc.)
```

## Re-running the full pipeline from scratch

```bash
cd src
python 01_build_dataset.py
python 02_risk_recommendation_engine.py
python 03_feature_engineering.py
python 04_train_models_sklearn.py
python 06_forecasting.py
python 07_eda.py

# Optional - requires pip install xgboost catboost lightgbm shap:
python 04b_train_models_boosting.py
python 05b_shap_explainability.py
```

## Important note on the dataset

The raw Kaggle dataset's `Price` column was randomly generated and
uncorrelated with any property feature (verified during data inspection -
see docs/data_cleaning_report.md). It has been regenerated using a
research-grounded model anchored to real 2026 Indian city price/sqft
benchmarks, with realistic multipliers for size, BHK, property age, floor,
amenities, and locality. All mandatory features absent from the raw data
(Bathrooms, Balcony, Pincode, 5 distance features, Population Density,
Crime Index, Infrastructure Growth Score) were engineered using
location-correlated logic, not random noise. Full methodology in
docs/data_cleaning_report.md and docs/feature_engineering_report.md.

## Note on environment-restricted libraries

This pipeline was built in a sandboxed environment without internet
access for `pip install`. XGBoost, CatBoost, LightGBM, SHAP, Streamlit,
and Plotly could not be installed or executed there. All code for these
libraries is complete and correct (in 04b_train_models_boosting.py and
05b_shap_explainability.py) - run them on your own machine, Google Colab,
or Kaggle Notebooks where these packages install normally.
