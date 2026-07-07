"""
Phase 4: Exploratory Data Analysis
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS  = BASE_DIR / 'reports'

sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 110

df = pd.read_csv(BASE_DIR / 'data/processed/real_estate_with_forecast.csv')

# UNIVARIATE
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].hist(df['Price_in_Lakhs'], bins=60, color='#2563eb', edgecolor='white')
axes[0].set_title('Price Distribution (Lakhs)')
axes[0].set_xlabel('Price (Rs Lakhs)'); axes[0].set_ylabel('Frequency')
axes[1].hist(df['Size_in_SqFt'], bins=50, color='#16a34a', edgecolor='white')
axes[1].set_title('Area Distribution (sq.ft)'); axes[1].set_xlabel('Size (sq.ft)')
top_cities = df['City'].value_counts().head(15)
axes[2].barh(top_cities.index[::-1], top_cities.values[::-1], color='#ea580c')
axes[2].set_title('Top 15 Cities by Listing Count'); axes[2].set_xlabel('Properties')
plt.tight_layout()
plt.savefig(REPORTS / 'eda_univariate.png', bbox_inches='tight'); plt.close()
print("Saved eda_univariate.png")

# BIVARIATE
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
sample = df.sample(n=8000, random_state=42)
axes[0].scatter(sample['Size_in_SqFt'], sample['Price_in_Lakhs'], alpha=0.25, s=10, color='#2563eb')
axes[0].set_title('Area vs Price'); axes[0].set_xlabel('Size (sq.ft)'); axes[0].set_ylabel('Price (Rs Lakhs)')
bhk_price = df.groupby('BHK')['Price_in_Lakhs'].mean()
axes[1].bar(bhk_price.index.astype(str), bhk_price.values, color='#7c3aed')
axes[1].set_title('BHK vs Average Price'); axes[1].set_xlabel('BHK'); axes[1].set_ylabel('Avg Price (Rs Lakhs)')
plt.tight_layout()
plt.savefig(REPORTS / 'eda_bivariate.png', bbox_inches='tight'); plt.close()
print("Saved eda_bivariate.png")

# MULTIVARIATE
numeric_cols = ['Price_in_Lakhs','Size_in_SqFt','BHK','Bathrooms','Balcony',
                'Age_of_Property','Floor_No','Total_Floors','Crime_Index',
                'Infrastructure_Growth_Score','Rental_Yield_Pct',
                'Expected_Appreciation_1Y_Pct','Risk_Score',
                'Hospital_Distance_km','School_Distance_km','Metro_Distance_km']
corr = df[numeric_cols].corr()
plt.figure(figsize=(13, 10))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            square=True, linewidths=0.5, cbar_kws={'shrink': 0.8})
plt.title('Correlation Matrix - Key Numeric Features', fontsize=14)
plt.tight_layout()
plt.savefig(REPORTS / 'eda_correlation_heatmap.png', bbox_inches='tight'); plt.close()
print("Saved eda_correlation_heatmap.png")

pivot = df.pivot_table(values='Price_per_SqFt', index='City_Tier', columns='Property_Type', aggfunc='mean')
plt.figure(figsize=(7, 4))
sns.heatmap(pivot, annot=True, fmt='.0f', cmap='YlOrRd')
plt.title('Avg Price/SqFt: City Tier x Property Type')
plt.tight_layout()
plt.savefig(REPORTS / 'eda_tier_propertytype_heatmap.png', bbox_inches='tight'); plt.close()
print("Saved eda_tier_propertytype_heatmap.png")

corr.to_csv(REPORTS / 'correlation_matrix.csv')
print("Done - all EDA charts saved.")
