"""
Extra charts for project report
"""
import pandas as pd
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS  = BASE_DIR / 'reports'

df = pd.read_csv(BASE_DIR / 'data/processed/real_estate_with_forecast.csv')
plt.rcParams['figure.dpi'] = 130

# Risk + Recommendation distribution
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
risk_colors = {'Low Risk':'#4F9A6E','Medium Risk':'#D4A24C','High Risk':'#C2533C'}
risk_counts = df['Risk_Category'].value_counts()
axes[0].pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%',
            colors=[risk_colors[l] for l in risk_counts.index], startangle=90)
axes[0].set_title('Risk Category Distribution')
rec_colors = {'BUY':'#4F9A6E','HOLD':'#D4A24C','SELL':'#C2533C'}
rec_counts = df['Recommendation'].value_counts()
axes[1].pie(rec_counts.values, labels=rec_counts.index, autopct='%1.1f%%',
            colors=[rec_colors[l] for l in rec_counts.index], startangle=90)
axes[1].set_title('Investment Recommendation Distribution')
plt.tight_layout()
plt.savefig(REPORTS / 'risk_recommendation_distribution.png', bbox_inches='tight'); plt.close()
print("Saved risk_recommendation_distribution.png")

# Forecast trajectory
tier_growth = df.groupby('City_Tier')[['Price_in_Lakhs','Forecast_1Y_Lakhs',
                                        'Forecast_3Y_Lakhs','Forecast_5Y_Lakhs']].mean()
fig, ax = plt.subplots(figsize=(9, 5.5))
x_labels = ['Today','1 Year','3 Years','5 Years']
colors = {'Tier 1':'#D4A24C','Tier 2':'#8B93A7','Tier 3':'#4F9A6E'}
for tier in ['Tier 1','Tier 2','Tier 3']:
    values = tier_growth.loc[tier].values
    ax.plot(x_labels, values, marker='o', label=tier, color=colors[tier], linewidth=2.5, markersize=8)
ax.set_ylabel('Average Price (Rs Lakhs)')
ax.set_title('5-Year Price Forecast by City Tier')
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(REPORTS / 'forecast_by_tier.png', bbox_inches='tight'); plt.close()
print("Saved forecast_by_tier.png")

# Model comparison
with open(BASE_DIR / 'reports/model_results_sklearn.json') as f:
    results = json.load(f)
models = list(results.keys())
r2_vals  = [results[m]['R2']  for m in models]
mae_vals = [results[m]['MAE'] for m in models]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].bar(models, r2_vals, color=['#8B93A7','#D4A24C','#4F9A6E'])
axes[0].set_title('R² Score by Model (higher is better)'); axes[0].set_ylim(0,1)
for i,v in enumerate(r2_vals): axes[0].text(i, v+0.02, f'{v:.3f}', ha='center', fontweight='bold')
axes[1].bar(models, mae_vals, color=['#8B93A7','#D4A24C','#4F9A6E'])
axes[1].set_title('MAE in Rs Lakhs (lower is better)')
for i,v in enumerate(mae_vals): axes[1].text(i, v+1, f'{v:.1f}', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(REPORTS / 'model_comparison_chart.png', bbox_inches='tight'); plt.close()
print("Saved model_comparison_chart.png")
