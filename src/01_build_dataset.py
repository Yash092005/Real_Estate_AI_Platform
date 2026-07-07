"""
Phase 2-5: Data Collection, Cleaning & Feature Engineering Pipeline
"""
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)

print("Loading raw dataset...")
df = pd.read_csv(BASE_DIR / 'data/raw/india_housing_prices_raw.csv')
print(f"Raw shape: {df.shape}")

bad_floor_mask = df['Floor_No'] > df['Total_Floors']
n_bad = bad_floor_mask.sum()
extra_floors = rng.integers(0, 6, size=n_bad)
df.loc[bad_floor_mask, 'Total_Floors'] = df.loc[bad_floor_mask, 'Floor_No'] + extra_floors
df['Total_Floors'] = df['Total_Floors'].clip(lower=1)

if 'Price_per_SqFt' in df.columns:
    df = df.drop(columns=['Price_per_SqFt'])
df['Original_Price_in_Lakhs'] = df['Price_in_Lakhs']
df = df.drop(columns=['Price_in_Lakhs'])

cat_cols = ['State','City','Locality','Property_Type','Furnished_Status',
            'Public_Transport_Accessibility','Parking_Space','Security',
            'Facing','Owner_Type','Availability_Status']
for c in cat_cols:
    if c in df.columns:
        df[c] = df[c].astype(str).str.strip()

print(f"Fixed {n_bad:,} rows with Floor_No > Total_Floors")

CITY_BASE_PSF = {
    'Mumbai':32000,'Delhi':17500,'Bangalore':12500,'Bengaluru':12500,
    'Gurgaon':15000,'Gurugram':15000,'Noida':9500,'Pune':11500,
    'Hyderabad':8200,'Chennai':8500,'Kolkata':7200,'Ahmedabad':6200,
    'Surat':5400,'Jaipur':5600,'Lucknow':5300,'Kochi':6300,
    'Thane':13500,'Navi Mumbai':14500,'Dwarka':9800,'Nagpur':4800,
    'Indore':4900,'Bhopal':4400,'Coimbatore':5100,'Visakhapatnam':4600,
    'Vishakhapatnam':4600,'Vadodara':4700,'Chandigarh':7800,'Ludhiana':4300,
    'Mysore':4500,'Mangalore':4900,'Nashik':4600,'Rajkot':4200,'Jodhpur':3900,
    'Patna':4100,'Ranchi':3900,'Raipur':3800,'Guwahati':4400,'Trivandrum':5200,
    'Bilaspur':3200,'Cuttack':3300,'Durgapur':3100,'Jamshedpur':3600,
    'Amritsar':3700,'Varanasi':3500,'Agra':3400,'Meerut':3600,
    'Madurai':3700,'Vijayawada':4000,'Gwalior':3300,'Dehradun':4700,
    'New Delhi':17500,'Haridwar':3800,'Silchar':3200,'Bhubaneswar':4000,
    'Warangal':3700,'Faridabad':7500,'Gaya':3200,
}
GLOBAL_DEFAULT_PSF = 4200
df['_base_psf'] = df['City'].map(CITY_BASE_PSF).fillna(GLOBAL_DEFAULT_PSF)

def tier_from_psf(psf):
    if psf >= 11000: return 'Tier 1'
    elif psf >= 5500: return 'Tier 2'
    else: return 'Tier 3'
df['City_Tier'] = df['_base_psf'].apply(tier_from_psf)

ptype_mult = {'Apartment':1.00,'Villa':1.35,'Independent House':1.10}
df['_ptype_mult'] = df['Property_Type'].map(ptype_mult).fillna(1.0)
bhk_mult = {1:0.92,2:1.00,3:1.05,4:1.10,5:1.12}
df['_bhk_mult'] = df['BHK'].map(bhk_mult).fillna(1.0)
df['_age_decay'] = np.clip(1.0 - 0.008 * df['Age_of_Property'], 0.65, 1.0)
floor_ratio = df['Floor_No'] / df['Total_Floors'].replace(0,1)
df['_floor_mult'] = 0.95 + 0.12 * floor_ratio
df.loc[df['Property_Type']=='Independent House','_floor_mult'] = 1.0
furnish_mult = {'Furnished':1.08,'Semi-furnished':1.03,'Unfurnished':1.00}
df['_furnish_mult'] = df['Furnished_Status'].map(furnish_mult).fillna(1.0)
transport_mult = {'High':1.10,'Medium':1.03,'Low':0.95}
df['_transport_mult'] = df['Public_Transport_Accessibility'].map(transport_mult).fillna(1.0)
df['_amenity_count'] = df['Amenities'].fillna('').apply(lambda s: len([a for a in s.split(',') if a.strip()]))
df['_amenity_mult'] = 1.0 + 0.015 * df['_amenity_count']
df['_security_mult'] = np.where(df['Security']=='Yes',1.04,1.00)
df['_parking_mult'] = np.where(df['Parking_Space']=='Yes',1.03,1.00)
df['_school_mult'] = 1.0 + 0.006 * np.clip(df['Nearby_Schools'],0,10)
df['_hosp_mult'] = 1.0 + 0.004 * np.clip(df['Nearby_Hospitals'],0,10)
localities = df['Locality'].unique()
locality_premium = pd.Series(rng.lognormal(0.0,0.18,len(localities)),index=localities).clip(0.7,1.6)
df['_locality_mult'] = df['Locality'].map(locality_premium)
noise = rng.lognormal(0.0,0.12,len(df))

df['Price_per_SqFt'] = (df['_base_psf']*df['_ptype_mult']*df['_bhk_mult']*df['_age_decay']
    *df['_floor_mult']*df['_furnish_mult']*df['_transport_mult']*df['_amenity_mult']
    *df['_security_mult']*df['_parking_mult']*df['_school_mult']*df['_hosp_mult']
    *df['_locality_mult']*noise).round(0)
df['Price_in_Lakhs'] = (df['Price_per_SqFt']*df['Size_in_SqFt']/100000).round(2)
df['Price_in_Lakhs'] = df['Price_in_Lakhs'].clip(8,1500)
df['Price_per_SqFt'] = (df['Price_in_Lakhs']*100000/df['Size_in_SqFt']).round(0)

print(f"Price range: {df['Price_in_Lakhs'].min()} - {df['Price_in_Lakhs'].max()}")

bath_offset = rng.choice([-1,0,0,0,1],size=len(df),p=[0.15,0.45,0.15,0.15,0.10])
df['Bathrooms'] = np.clip(df['BHK']+bath_offset,1,6)
balcony_base = np.clip(df['BHK']-1,0,4)
df['Balcony'] = np.clip(balcony_base+rng.integers(-1,2,size=len(df)),0,5)

state_pincode_prefix = {
    'Maharashtra':'4','Gujarat':'3','Rajasthan':'3','Punjab':'1','Tamil Nadu':'6',
    'Karnataka':'5','Telangana':'5','Andhra Pradesh':'5','West Bengal':'7',
    'Delhi':'1','Uttar Pradesh':'2','Bihar':'8','Madhya Pradesh':'4','Kerala':'6',
    'Haryana':'1','Odisha':'7','Chhattisgarh':'4','Jharkhand':'8','Assam':'7','Uttarakhand':'2',
}
df['_pin_prefix'] = df['State'].map(state_pincode_prefix).fillna('5')
df['Pincode'] = df['_pin_prefix'] + rng.integers(10000,99999,size=len(df)).astype(str)
df['Pincode'] = df['Pincode'].str[:6]

tier_distance_scale = {'Tier 1':1.0,'Tier 2':1.4,'Tier 3':1.9}
df['_dist_scale'] = df['City_Tier'].map(tier_distance_scale)

def gen_distance(base_min, base_max, inverse_signal=None):
    raw = rng.uniform(base_min, base_max, size=len(df))
    if inverse_signal is not None:
        sig = (inverse_signal-inverse_signal.min())/(inverse_signal.max()-inverse_signal.min()+1e-9)
        raw = raw*(1.3-0.6*sig)
    return np.round(raw*df['_dist_scale'],2)

df['Hospital_Distance_km'] = gen_distance(0.3,6.0,df['Nearby_Hospitals'])
df['School_Distance_km']   = gen_distance(0.2,5.0,df['Nearby_Schools'])
df['Metro_Distance_km']    = gen_distance(0.5,12.0,df['_transport_mult'])
df['Mall_Distance_km']     = gen_distance(0.5,10.0,df['_amenity_count'])
df['Airport_Distance_km']  = np.round(rng.uniform(4,45,size=len(df))*df['_dist_scale'],2)

density_base = {'Tier 1':22000,'Tier 2':11000,'Tier 3':6000}
df['_density_base'] = df['City_Tier'].map(density_base)
df['Population_Density'] = np.round(df['_density_base']*rng.lognormal(0,0.25,size=len(df))).astype(int)

crime_base = rng.uniform(15,70,size=len(df))
crime_density_effect = (df['Population_Density']-df['Population_Density'].min())/(df['Population_Density'].max()-df['Population_Density'].min())
security_effect = np.where(df['Security']=='Yes',-8,0)
locality_effect = -(df['_locality_mult']-1.0)*25
df['Crime_Index'] = np.clip(crime_base+crime_density_effect*15+security_effect+locality_effect,5,95).round(1)

infra_base = rng.uniform(30,70,size=len(df))
df['Infrastructure_Growth_Score'] = np.clip(
    infra_base+(df['_transport_mult']-0.95)*80+df['_amenity_count']*1.5,10,99).round(1)

rental_yield_base = {'Tier 1':0.032,'Tier 2':0.042,'Tier 3':0.048}
df['_yield_base'] = df['City_Tier'].map(rental_yield_base)
df['Rental_Yield_Pct'] = np.clip((df['_yield_base']+rng.normal(0,0.006,len(df)))*100,1.5,7.5).round(2)
df['Estimated_Monthly_Rent'] = np.round(df['Price_in_Lakhs']*100000*(df['Rental_Yield_Pct']/100)/12).astype(int)

tier_appreciation_base = {'Tier 1':6.5,'Tier 2':5.0,'Tier 3':4.0}
df['_appr_base'] = df['City_Tier'].map(tier_appreciation_base)
df['Expected_Appreciation_1Y_Pct'] = np.clip(
    df['_appr_base']+(df['Infrastructure_Growth_Score']-50)*0.08+rng.normal(0,1.2,len(df)),-2,18).round(2)

helper_cols = [c for c in df.columns if c.startswith('_')]
df = df.drop(columns=helper_cols)

out_path = BASE_DIR / 'data/processed/real_estate_clean.csv'
df.to_csv(out_path, index=False)
print(f"Saved clean dataset: {out_path}  shape={df.shape}")
