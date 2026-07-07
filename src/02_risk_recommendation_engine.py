"""
Phase 8-9: Risk Score Engine & Investment Recommendation Engine
"""
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

df = pd.read_csv(BASE_DIR / 'data/processed/real_estate_clean.csv')
print(f"Loaded: {df.shape}")

group_cols = ['City','BHK','Property_Type']
expected_psf = df.groupby(group_cols)['Price_per_SqFt'].transform('median')
df['Expected_Price_per_SqFt'] = expected_psf
df['Valuation_Gap_Pct'] = ((df['Price_per_SqFt']-df['Expected_Price_per_SqFt'])/df['Expected_Price_per_SqFt']*100).round(2)

def valuation_label(gap):
    if gap <= -8: return 'Undervalued'
    elif gap >= 8: return 'Overvalued'
    else: return 'Fairly Valued'
df['Valuation_Status'] = df['Valuation_Gap_Pct'].apply(valuation_label)

city_stats = df.groupby('City')['Price_per_SqFt'].agg(['mean','std']).rename(columns={'mean':'city_mean_psf','std':'city_std_psf'})
city_stats['volatility_cv'] = city_stats['city_std_psf']/city_stats['city_mean_psf']
df = df.merge(city_stats[['volatility_cv']], on=None, left_on='City', right_index=True, how='left')

vol_min,vol_max = df['volatility_cv'].min(),df['volatility_cv'].max()
df['Volatility_Score'] = ((df['volatility_cv']-vol_min)/(vol_max-vol_min)*100).round(1)
df['Demand_Weakness_Score'] = (100-df['Infrastructure_Growth_Score']).round(1)

def normalize(s): return (s-s.min())/(s.max()-s.min())*100
risk = pd.DataFrame({'crime':normalize(df['Crime_Index']),'age':normalize(df['Age_of_Property']),
                     'vol':df['Volatility_Score'],'demand':df['Demand_Weakness_Score']})
df['Risk_Score'] = (risk['crime']*0.30+risk['age']*0.20+risk['vol']*0.25+risk['demand']*0.25).round(1)
df['Risk_Category'] = df['Risk_Score'].apply(lambda s: 'Low Risk' if s<35 else 'Medium Risk' if s<60 else 'High Risk')

print("Risk Category:", df['Risk_Category'].value_counts().to_dict())

df['ROI_Score'] = (df['Rental_Yield_Pct']+df['Expected_Appreciation_1Y_Pct']).round(2)
roi_33,roi_66 = df['ROI_Score'].quantile([0.33,0.66])
df['ROI_Category'] = df['ROI_Score'].apply(lambda r: 'High' if r>=roi_66 else 'Medium' if r>=roi_33 else 'Low')

def recommend(row):
    high_roi = row['ROI_Category']=='High'
    med_roi  = row['ROI_Category']=='Medium'
    high_risk= row['Risk_Category']=='High Risk'
    underval = row['Valuation_Status']=='Undervalued'
    overval  = row['Valuation_Status']=='Overvalued'
    if high_roi and not high_risk and not overval: return 'BUY'
    if underval and med_roi and not high_risk: return 'BUY'
    if row['ROI_Category']=='Low' and high_risk: return 'SELL'
    if overval and high_risk: return 'SELL'
    return 'HOLD'
df['Recommendation'] = df.apply(recommend, axis=1)

print("Recommendation:", df['Recommendation'].value_counts().to_dict())

df = df.drop(columns=['volatility_cv'])
out_path = BASE_DIR / 'data/processed/real_estate_final.csv'
df.to_csv(out_path, index=False)
print(f"Saved: {out_path}  shape={df.shape}")
