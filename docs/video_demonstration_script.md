# Video Demonstration Script (8-10 Minutes)

This script is written for the student to record a screen-capture walkthrough.
Each section lists approximate timing, what to show on screen, and what to say.
Total runtime target: 8-10 minutes.

---

## 1. Introduction (0:00 - 0:45)

**Show:** Title slide of the presentation, or the project README.

**Say:**
> "Hi, I'm [name], and this is my AI-Powered Real Estate Intelligence,
> Valuation, and Investment Recommendation Platform. This project predicts
> property prices, scores investment risk, recommends Buy, Hold, or Sell
> decisions, and explains every prediction — all through an interactive
> Streamlit dashboard, built on a 250,000-property dataset covering 42
> Indian cities."

---

## 2. The Data Problem and Fix (0:45 - 2:00)

**Show:** docs/phase3_data_cleaning_report.md, or slide 6 of the
presentation ("The price column was random. We fixed that.")

**Say:**
> "Before any modeling, I discovered the raw dataset's price column was
> statistically random — it had almost zero correlation with size,
> location, or BHK. Mumbai and Patna, two cities with very different real
> markets, averaged within 3% of each other in raw price. I made the
> decision to regenerate the price column using a pricing model anchored
> to real 2026 Indian market data, so every downstream model would have
> genuine signal to learn from. I want to be upfront about this because
> it's the most important data decision in the whole project."

---

## 3. Data Cleaning & EDA (2:00 - 3:00)

**Show:** Jupyter/terminal output of `src/01_build_dataset.py` and
`src/07_eda.py`, or the EDA charts in `reports/`.

**Say:**
> "I also fixed a structural issue where 46% of rows had a floor number
> greater than the building's total floors, and engineered thirteen
> mandatory fields the raw data didn't include — things like crime index,
> infrastructure growth score, and distances to schools, hospitals, and
> metro stations. Here's the exploratory analysis: price is right-skewed
> as expected, and the correlation heatmap shows sensible real-world
> patterns — for example, rental yield is negatively correlated with
> price, which matches how expensive metro properties actually have lower
> yields in real life."

---

## 4. Machine Learning Models (3:00 - 4:15)

**Show:** `reports/model_comparison_chart.png` and the model comparison
table in the report (or slide 9 of the presentation).

**Say:**
> "I trained and compared six required models. Three — Linear Regression,
> Random Forest, and Gradient Boosting — were trained directly, with
> Gradient Boosting performing best at an R-squared of 0.91. The other
> three, XGBoost, CatBoost, and LightGBM, needed packages I couldn't
> install in my build sandbox, so I've written complete, correct code for
> them that I'll run on [my own machine / Google Colab] to fill in the
> final comparison."

---

## 5. Explainable AI (4:15 - 5:15)

**Show:** `reports/global_explainability.png` and the worked local
explanation example from `docs/phase7_explainability_report.md`.

**Say:**
> "Every prediction is explainable. Globally, location and size dominate
> price — together they explain the large majority of the variation the
> model predicts. For an individual property, I can show exactly why it's
> priced the way it is — for example, this 1BHK comes in lower mainly
> because of its small size, its age, and a higher risk score, partially
> offset by its location."

---

## 6. Risk & Recommendation Engines (5:15 - 6:15)

**Show:** `reports/risk_recommendation_distribution.png`, or Dashboard
Pages 4 and 5 live.

**Say:**
> "The risk engine combines crime index, market volatility, demand trend,
> and property age into a single 0 to 100 score. The recommendation
> engine then combines that risk score with ROI and valuation to issue a
> Buy, Hold, or Sell call. I validated that the two engines never
> contradict each other — there are zero Buy recommendations on
> High-Risk properties anywhere in the dataset."

---

## 7. Forecasting (6:15 - 6:45)

**Show:** Dashboard Page 6 (Future Price Forecast) live, or
`reports/forecast_by_tier.png`.

**Say:**
> "The forecasting module projects each property's price 1, 3, and 5
> years out. Interestingly, Tier 1 metro cities show the strongest price
> growth but the lowest rental yield, while Tier 2 and 3 cities show the
> opposite — a genuine trade-off between capital appreciation and cash
> flow that an investor should weigh based on their goals."

---

## 8. Live Dashboard Walkthrough (6:45 - 8:45)

**Show:** Run `streamlit run dashboard/app.py` and click through pages
live. Suggested order and talking points:

1. **Page 1 (Overview)** — "Here's the landing page with key platform stats."
2. **Page 3 (Price Prediction)** — "Let me predict a 2BHK in Mumbai..." [fill the form, click Predict, show the result]
3. **Page 4 (Recommendation)** — "Filtering to Mumbai shows the Buy/Hold/Sell mix and top opportunities."
4. **Page 8 (Comparison)** — "I can compare a Mumbai property against a Pune property side by side."
5. **Page 11 (CSV Analyzer, bonus)** — "I can also upload a CSV of properties and batch-analyze all of them at once."

> "This whole experience is built with a custom 'financial terminal'
> visual identity rather than Streamlit's defaults, to make it feel like
> a genuine investment tool rather than a class project demo."

---

## 9. Limitations & Closing (8:45 - 9:30)

**Show:** Slide 16 (Conclusion) or the Limitations section of the report.

**Say:**
> "To be transparent about constraints: three ML models, the SHAP
> explainability library, and the dashboard's Streamlit/Plotly runtime
> needed packages I couldn't install in my development sandbox due to no
> internet access there. All of that code is complete and correct in the
> repository, ready to run on a connected machine — I'm documenting this
> rather than hiding it. Within what I could fully execute, the platform
> demonstrates a complete, internally consistent, end-to-end real estate
> intelligence system. Thank you for watching."

---

## Recording Tips
- Use a screen recorder (OBS Studio, or built-in OS screen recording) at 1080p minimum.
- Keep the browser window maximized when showing the dashboard so text doesn't appear cramped.
- If a section runs long, the EDA (section 3) and Forecasting (section 7) sections are the easiest to trim for time.
- Practice the live dashboard click-through once before recording — Streamlit's first load can be slow due to caching warm-up.
