# Phase 2: Data Collection

## Dataset Source Report

### Primary Source
**India Housing Prices Dataset** — publicly available on Kaggle
(`kaggle.com/datasets/ankushpanday1/india-house-price-prediction`),
covering property listings across 20 Indian states and 42 cities.
Original size: 250,000 rows, 22 columns.

### Why this source
- Clears the brief's 15,000-record minimum by a wide margin (250,000 rows)
- Covers real Indian state/city/locality names, giving genuine geographic
  structure to work with
- Includes most of the "Property Information" and "Property
  Characteristics" mandatory fields out of the box (BHK, floor, furnished
  status, parking, security, amenities, age, size)

### Known limitations identified during inspection (see Cleaning Report
for full detail and remediation)
1. The raw `Price_in_Lakhs` and `Price_per_SqFt` columns were statistically
   uncorrelated with every other feature (size, location, BHK, age) —
   consistent with randomly generated values rather than real market
   prices. These were regenerated using a research-grounded pricing model
   (documented in the Cleaning Report).
2. `Floor_No` exceeded `Total_Floors` in ~46% of rows — a logical
   impossibility, corrected during cleaning.
3. The dataset did not include several mandatory fields from the project
   brief: Bathrooms, Balcony, Pincode, distances to Hospital/School/
   Metro/Mall/Airport, Population Density, Crime Index, and Infrastructure
   Growth Score. These were engineered (Phase 3/5) using location-correlated
   logic rather than collected, since live scraping of Housing.com /
   MagicBricks / 99acres was not feasible within this project's tooling
   constraints.

### Supplementary research sources (used to calibrate synthetic features
realistically, not merged as row-level data)
- Market reports on average residential price/sq.ft across Mumbai, Delhi
  NCR, Bangalore, Pune, and other metros (2026), used to anchor the
  regenerated price model to real-world price levels
- Published rental yield ranges for Indian metros (typically 2-5% gross
  annual), used to calibrate the Rental Yield engineering

## Data Dictionary

| Column | Type | Description | Source |
|---|---|---|---|
| ID | int | Unique property identifier | Raw |
| State | str | Indian state | Raw |
| City | str | City name | Raw |
| Locality | str | Neighbourhood/locality within city | Raw |
| Property_Type | str | Apartment / Villa / Independent House | Raw |
| BHK | int | Number of bedrooms (1-5) | Raw |
| Size_in_SqFt | int | Built-up area in square feet | Raw |
| Year_Built | int | Year of construction | Raw |
| Furnished_Status | str | Unfurnished / Semi-furnished / Furnished | Raw |
| Floor_No | int | Floor the unit is on | Raw (cleaned) |
| Total_Floors | int | Total floors in the building | Raw (cleaned) |
| Age_of_Property | int | Property age in years | Raw |
| Nearby_Schools | int | Count of nearby schools | Raw |
| Nearby_Hospitals | int | Count of nearby hospitals | Raw |
| Public_Transport_Accessibility | str | Low / Medium / High | Raw |
| Parking_Space | str | Yes / No | Raw |
| Security | str | Yes / No | Raw |
| Amenities | str | Comma-separated amenity list | Raw |
| Facing | str | North / South / East / West | Raw |
| Owner_Type | str | Owner / Builder / Broker | Raw |
| Availability_Status | str | Ready_to_Move / Under_Construction | Raw |
| Original_Price_in_Lakhs | float | The raw, randomly-generated price (retained for transparency, not used in modeling) | Raw |
| City_Tier | str | Tier 1/2/3 classification derived from city price level | Engineered |
| Price_per_SqFt | float | Recomputed price per sq.ft (regenerated price ÷ size) | Engineered |
| **Price_in_Lakhs** | float | **Regenerated target variable** — realistic price in ₹ Lakhs | Engineered |
| Bathrooms | int | Number of bathrooms | Engineered |
| Balcony | int | Number of balconies | Engineered |
| Pincode | int | 6-digit postal code (state-consistent prefix) | Engineered |
| Hospital_Distance_km | float | Distance to nearest hospital (km) | Engineered |
| School_Distance_km | float | Distance to nearest school (km) | Engineered |
| Metro_Distance_km | float | Distance to nearest metro/transit (km) | Engineered |
| Mall_Distance_km | float | Distance to nearest mall (km) | Engineered |
| Airport_Distance_km | float | Distance to nearest airport (km) | Engineered |
| Population_Density | int | People per sq.km in locality | Engineered |
| Crime_Index | float | 0-100 scale, lower = safer | Engineered |
| Infrastructure_Growth_Score | float | 0-100 scale, higher = more growth potential | Engineered |
| Rental_Yield_Pct | float | Estimated gross annual rental yield (%) | Engineered |
| Estimated_Monthly_Rent | int | Estimated monthly rent (₹) | Engineered (derived from price) |
| Expected_Appreciation_1Y_Pct | float | Expected 1-year price appreciation (%) | Engineered |
| Expected_Price_per_SqFt | float | Locality-median price/sqft benchmark | Derived |
| Valuation_Gap_Pct | float | % difference from locality benchmark | Derived |
| Valuation_Status | str | Undervalued / Fairly Valued / Overvalued | Derived |
| Volatility_Score | float | 0-100, city-level price dispersion | Derived |
| Demand_Weakness_Score | float | 0-100, inverse of infrastructure growth | Derived |
| Risk_Score | float | 0-100 composite risk score | Derived |
| Risk_Category | str | Low / Medium / High Risk | Derived |
| ROI_Score | float | Rental yield + appreciation, combined | Derived |
| ROI_Category | str | Low / Medium / High | Derived |
| Recommendation | str | BUY / HOLD / SELL | Derived |
| Forecast_1Y/3Y/5Y_Lakhs | float | Projected future price | Derived |
| Forecast_1Y/3Y/5Y_Growth_Pct | float | Projected % growth | Derived |

## Raw Dataset Folder
The original, unmodified upload is retained at
`data/raw/india_housing_prices_raw.csv` (250,000 rows × 22 columns) for
audit/reproducibility purposes.
