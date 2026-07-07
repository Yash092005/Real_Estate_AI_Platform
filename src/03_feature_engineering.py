"""
Phase 5: Feature Engineering - encoding, scaling, feature selection
"""
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor

BASE_DIR = Path(__file__).resolve().parent.parent

df = pd.read_csv(BASE_DIR / 'data/processed/real_estate_final.csv')
print(f"Loaded: {df.shape}")

TARGET = 'Price_in_Lakhs'

drop_cols = [
    'ID', 'Original_Price_in_Lakhs',
    'Price_per_SqFt', 'Expected_Price_per_SqFt', 'Valuation_Gap_Pct', 'Valuation_Status',
    'Locality', 'Pincode',
    'Year_Built', 'Demand_Weakness_Score',
    'Risk_Category', 'Recommendation',
]
model_df = df.drop(columns=[c for c in drop_cols if c in df.columns])

redundant = ['Population_Density', 'City_Tier']
model_df = model_df.drop(columns=[c for c in redundant if c in model_df.columns])

price_leakage = ['Estimated_Monthly_Rent', 'ROI_Score', 'ROI_Category']
model_df = model_df.drop(columns=[c for c in price_leakage if c in model_df.columns])

binary_cols = ['Parking_Space', 'Security']
for c in binary_cols:
    le = LabelEncoder()
    model_df[c] = le.fit_transform(model_df[c].astype(str))

ordinal_maps = {
    'Furnished_Status':              {'Unfurnished': 0, 'Semi-furnished': 1, 'Furnished': 2},
    'Public_Transport_Accessibility':{'Low': 0, 'Medium': 1, 'High': 2},
    'Availability_Status':           {'Under_Construction': 0, 'Ready_to_Move': 1},
}
for c, mapping in ordinal_maps.items():
    if c in model_df.columns:
        model_df[c] = model_df[c].map(mapping)

def target_encode(series, target, smoothing=20):
    global_mean = target.mean()
    agg = target.groupby(series).agg(['mean', 'count'])
    smoothed = (agg['mean'] * agg['count'] + global_mean * smoothing) / (agg['count'] + smoothing)
    return series.map(smoothed), smoothed

model_df['City_TargetEnc'],  city_enc_map  = target_encode(model_df['City'],  model_df[TARGET])
model_df['State_TargetEnc'], state_enc_map = target_encode(model_df['State'], model_df[TARGET])
model_df = model_df.drop(columns=['City', 'State'])

onehot_cols = ['Property_Type', 'Facing', 'Owner_Type']
model_df = pd.get_dummies(model_df, columns=[c for c in onehot_cols if c in model_df.columns], drop_first=True)

if 'Amenities' in model_df.columns:
    model_df['Amenity_Count'] = df['Amenities'].fillna('').apply(
        lambda s: len([a for a in s.split(',') if a.strip()]))
    model_df = model_df.drop(columns=['Amenities'])

print(f"After encoding: {model_df.shape}")

X = model_df.drop(columns=[TARGET])
y = model_df[TARGET]

rf_selector = RandomForestRegressor(n_estimators=40, max_depth=10, random_state=42, n_jobs=-1)
rf_sample = X.sample(n=min(60000, len(X)), random_state=42).index
rf_selector.fit(X.loc[rf_sample], y.loc[rf_sample])
importance_df = pd.DataFrame({'feature': X.columns,
                               'importance': rf_selector.feature_importances_
                              }).sort_values('importance', ascending=False)
print("Top 10 features:")
print(importance_df.head(10).to_string(index=False))

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)

model_df.to_csv(BASE_DIR / 'data/processed/model_ready_unscaled.csv', index=False)
X_scaled_full = X_scaled.copy(); X_scaled_full[TARGET] = y.values
X_scaled_full.to_csv(BASE_DIR / 'data/processed/model_ready_scaled.csv', index=False)
importance_df.to_csv(BASE_DIR / 'reports/feature_importance_initial.csv', index=False)

joblib.dump(list(X.columns),          BASE_DIR / 'models/feature_columns.joblib')
joblib.dump(city_enc_map.to_dict(),   BASE_DIR / 'models/city_enc_map.joblib')
joblib.dump(state_enc_map.to_dict(),  BASE_DIR / 'models/state_enc_map.joblib')

print(f"\nSaved model_ready_unscaled.csv: {model_df.shape}")
print("Saved feature_columns, city_enc_map, state_enc_map joblib files")
