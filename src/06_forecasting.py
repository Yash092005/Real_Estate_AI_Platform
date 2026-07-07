"""
Phase 10: Future Price Forecasting
"""
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(123)

df = pd.read_csv(BASE_DIR / 'data/processed/real_estate_final.csv')
g1 = df['Expected_Appreciation_1Y_Pct']/100
moderation = 0.85
long_run_avg = {'Tier 1':0.045,'Tier 2':0.038,'Tier 3':0.032}
df['_long_run_g'] = df['City_Tier'].map(long_run_avg)
df['_g1'] = g1

def project_price(row, years):
    price = row['Price_in_Lakhs']
    g = row['_g1']
    long_run = row['_long_run_g']
    for yr in range(1, years+1):
        g = g*(moderation**(yr-1))+long_run*(1-moderation**(yr-1))
        price = price*(1+g)
    return price

df['Forecast_1Y_Lakhs'] = df.apply(lambda r: project_price(r,1), axis=1).round(2)
df['Forecast_3Y_Lakhs'] = df.apply(lambda r: project_price(r,3), axis=1).round(2)
df['Forecast_5Y_Lakhs'] = df.apply(lambda r: project_price(r,5), axis=1).round(2)
df['Forecast_1Y_Growth_Pct'] = ((df['Forecast_1Y_Lakhs']/df['Price_in_Lakhs']-1)*100).round(2)
df['Forecast_3Y_Growth_Pct'] = ((df['Forecast_3Y_Lakhs']/df['Price_in_Lakhs']-1)*100).round(2)
df['Forecast_5Y_Growth_Pct'] = ((df['Forecast_5Y_Lakhs']/df['Price_in_Lakhs']-1)*100).round(2)

df = df.drop(columns=['_long_run_g','_g1'])
out_path = BASE_DIR / 'data/processed/real_estate_with_forecast.csv'
df.to_csv(out_path, index=False)
print(f"Saved: {out_path}  shape={df.shape}")
print(df.groupby('City_Tier')[['Forecast_1Y_Growth_Pct','Forecast_5Y_Growth_Pct']].mean().round(2))
