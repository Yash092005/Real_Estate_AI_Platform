"""
style_utils.py - Shared CSS, data loading, and helper functions for all
dashboard pages. Implements the "financial terminal" visual identity:
deep charcoal/navy base, warm gold accent, serif display headers,
monospace figures, and a consistent risk-ribbon card pattern.
"""
import streamlit as st
import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# DESIGN TOKENS
# ---------------------------------------------------------------------------
COLORS = {
    'bg': '#11151C',
    'bg_panel': '#1A2030',
    'bg_panel_light': '#212840',
    'gold': '#D4A24C',
    'gold_soft': '#E8C68A',
    'cream': '#E8E6DF',
    'muted': '#8B93A7',
    'low_risk': '#4F9A6E',
    'medium_risk': '#D4A24C',
    'high_risk': '#C2533C',
    'buy': '#4F9A6E',
    'hold': '#D4A24C',
    'sell': '#C2533C',
    'grid': '#2A3142',
}

RISK_COLOR_MAP = {'Low Risk': COLORS['low_risk'], 'Medium Risk': COLORS['medium_risk'], 'High Risk': COLORS['high_risk']}
REC_COLOR_MAP = {'BUY': COLORS['buy'], 'HOLD': COLORS['hold'], 'SELL': COLORS['sell']}

CUSTOM_CSS = f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=JetBrains+Mono:wght@400;500;700&family=Inter:wght@400;500;600&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}

    .stApp {{
        background-color: {COLORS['bg']};
    }}

    h1, h2, h3 {{
        font-family: 'Fraunces', serif !important;
        color: {COLORS['cream']} !important;
        letter-spacing: -0.01em;
    }}

    .platform-eyebrow {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: {COLORS['gold']};
        margin-bottom: 0.2rem;
    }}

    .metric-figure {{
        font-family: 'JetBrains Mono', monospace;
        font-weight: 700;
    }}

    .risk-card {{
        background: {COLORS['bg_panel']};
        border-left: 4px solid var(--accent-color, {COLORS['gold']});
        border-radius: 6px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }}

    .badge {{
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        padding: 0.25rem 0.65rem;
        border-radius: 4px;
        text-transform: uppercase;
    }}

    .divider-gold {{
        height: 1px;
        background: linear-gradient(90deg, {COLORS['gold']}, transparent);
        margin: 1.5rem 0;
        border: none;
    }}

    [data-testid="stSidebar"] {{
        background-color: {COLORS['bg_panel']};
        border-right: 1px solid {COLORS['grid']};
    }}

    [data-testid="stMetricValue"] {{
        font-family: 'JetBrains Mono', monospace !important;
        color: {COLORS['gold_soft']} !important;
    }}

    [data-testid="stMetricLabel"] {{
        color: {COLORS['muted']} !important;
        font-size: 0.78rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}

    div[data-baseweb="tab-list"] {{
        gap: 4px;
    }}
</style>
"""

def inject_css():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

def eyebrow(text):
    st.markdown(f'<div class="platform-eyebrow">{text}</div>', unsafe_allow_html=True)

def gold_divider():
    st.markdown('<hr class="divider-gold"/>', unsafe_allow_html=True)

def badge_html(text, color):
    return f'<span class="badge" style="background:{color}22; color:{color}; border:1px solid {color}55;">{text}</span>'

def risk_card_html(title, value, accent_color, subtitle=""):
    return f"""
    <div class="risk-card" style="--accent-color:{accent_color}">
        <div style="color:{COLORS['muted']}; font-size:0.78rem; text-transform:uppercase; letter-spacing:0.05em;">{title}</div>
        <div class="metric-figure" style="font-size:1.7rem; color:{accent_color}; margin-top:0.2rem;">{value}</div>
        <div style="color:{COLORS['muted']}; font-size:0.82rem; margin-top:0.1rem;">{subtitle}</div>
    </div>
    """

# ---------------------------------------------------------------------------
# DATA LOADING (cached)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'processed', 'real_estate_with_forecast.csv'))
    return df

@st.cache_resource
def load_predictor():
    from predictor import RealEstatePredictor
    return RealEstatePredictor()

@st.cache_data
def load_model_results():
    import json
    with open(os.path.join(BASE_DIR, 'reports', 'model_results_sklearn.json')) as f:
        return json.load(f)

@st.cache_data
def load_importance():
    impurity = pd.read_csv(os.path.join(BASE_DIR, 'reports', 'global_importance_impurity.csv'))
    permutation = pd.read_csv(os.path.join(BASE_DIR, 'reports', 'global_importance_permutation.csv'))
    return impurity, permutation

# Plotly theme matching the dashboard palette
PLOTLY_LAYOUT = dict(
    paper_bgcolor=COLORS['bg'],
    plot_bgcolor=COLORS['bg'],
    font=dict(color=COLORS['cream'], family='Inter'),
    xaxis=dict(gridcolor=COLORS['grid'], zerolinecolor=COLORS['grid']),
    yaxis=dict(gridcolor=COLORS['grid'], zerolinecolor=COLORS['grid']),
    legend=dict(bgcolor='rgba(0,0,0,0)'),
    margin=dict(t=50, b=40, l=40, r=30),
)
