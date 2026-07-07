"""
predictor.py - Self-contained prediction utility for the Streamlit dashboard.

Wraps the trained Gradient Boosting model with the exact same encoding
logic used in 03_feature_engineering.py so that live user input from the
dashboard form gets transformed identically to training data.
"""
import pandas as pd
import numpy as np
import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ORDINAL_MAPS = {
    'Furnished_Status': {'Unfurnished': 0, 'Semi-furnished': 1, 'Furnished': 2},
    'Public_Transport_Accessibility': {'Low': 0, 'Medium': 1, 'High': 2},
    'Availability_Status': {'Under_Construction': 0, 'Ready_to_Move': 1},
}
BINARY_MAPS = {
    'Parking_Space': {'No': 0, 'Yes': 1},
    'Security': {'No': 0, 'Yes': 1},
}

class RealEstatePredictor:
    def __init__(self):
        self.model = joblib.load(os.path.join(BASE_DIR, 'models', 'gradient_boosting.joblib'))
        self.full_df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'processed', 'real_estate_with_forecast.csv'))
        self.feature_columns = joblib.load(os.path.join(BASE_DIR, 'models', 'feature_columns.joblib'))
        self.city_enc_map = joblib.load(os.path.join(BASE_DIR, 'models', 'city_enc_map.joblib'))
        self.state_enc_map = joblib.load(os.path.join(BASE_DIR, 'models', 'state_enc_map.joblib'))
        self.global_mean_price = self.full_df['Price_in_Lakhs'].mean()

    def _build_feature_row(self, inputs: dict) -> pd.DataFrame:
        row = {col: 0 for col in self.feature_columns}

        row['BHK'] = inputs['bhk']
        row['Size_in_SqFt'] = inputs['size_sqft']
        row['Floor_No'] = inputs['floor_no']
        row['Total_Floors'] = inputs['total_floors']
        row['Age_of_Property'] = inputs['age']
        row['Nearby_Schools'] = inputs['nearby_schools']
        row['Nearby_Hospitals'] = inputs['nearby_hospitals']
        row['Bathrooms'] = inputs['bathrooms']
        row['Balcony'] = inputs['balcony']
        row['Hospital_Distance_km'] = inputs['hospital_distance']
        row['School_Distance_km'] = inputs['school_distance']
        row['Metro_Distance_km'] = inputs['metro_distance']
        row['Mall_Distance_km'] = inputs['mall_distance']
        row['Airport_Distance_km'] = inputs['airport_distance']
        row['Crime_Index'] = inputs['crime_index']
        row['Infrastructure_Growth_Score'] = inputs['infra_score']
        row['Rental_Yield_Pct'] = inputs['rental_yield']
        row['Expected_Appreciation_1Y_Pct'] = inputs['appreciation']
        row['Risk_Score'] = inputs['risk_score']
        row['Amenity_Count'] = inputs['amenity_count']

        row['Furnished_Status'] = ORDINAL_MAPS['Furnished_Status'][inputs['furnished_status']]
        row['Public_Transport_Accessibility'] = ORDINAL_MAPS['Public_Transport_Accessibility'][inputs['transport_access']]
        row['Availability_Status'] = ORDINAL_MAPS['Availability_Status'][inputs['availability']]
        row['Parking_Space'] = BINARY_MAPS['Parking_Space'][inputs['parking']]
        row['Security'] = BINARY_MAPS['Security'][inputs['security']]

        row['City_TargetEnc'] = self.city_enc_map.get(inputs['city'], self.global_mean_price)
        row['State_TargetEnc'] = self.state_enc_map.get(inputs['state'], self.global_mean_price)

        ptype_col = f"Property_Type_{inputs['property_type']}"
        if ptype_col in row:
            row[ptype_col] = 1
        facing_col = f"Facing_{inputs['facing']}"
        if facing_col in row:
            row[facing_col] = 1
        owner_col = f"Owner_Type_{inputs['owner_type']}"
        if owner_col in row:
            row[owner_col] = 1

        return pd.DataFrame([row])[self.feature_columns]

    def predict(self, inputs: dict) -> float:
        X = self._build_feature_row(inputs)
        return float(self.model.predict(X)[0])

    def get_city_defaults(self, city: str) -> dict:
        """Pull realistic default field values for a chosen city from the dataset,
        so the dashboard form can pre-fill sensible distances/crime/infra values."""
        city_data = self.full_df[self.full_df['City'] == city]
        if len(city_data) == 0:
            city_data = self.full_df
        return {
            'hospital_distance': round(float(city_data['Hospital_Distance_km'].median()), 2),
            'school_distance': round(float(city_data['School_Distance_km'].median()), 2),
            'metro_distance': round(float(city_data['Metro_Distance_km'].median()), 2),
            'mall_distance': round(float(city_data['Mall_Distance_km'].median()), 2),
            'airport_distance': round(float(city_data['Airport_Distance_km'].median()), 2),
            'crime_index': round(float(city_data['Crime_Index'].median()), 1),
            'infra_score': round(float(city_data['Infrastructure_Growth_Score'].median()), 1),
            'rental_yield': round(float(city_data['Rental_Yield_Pct'].median()), 2),
            'appreciation': round(float(city_data['Expected_Appreciation_1Y_Pct'].median()), 2),
            'risk_score': round(float(city_data['Risk_Score'].median()), 1),
            'state': city_data['State'].mode()[0] if len(city_data) > 0 else 'Maharashtra',
        }
