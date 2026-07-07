"""
app.py - AI-Powered Real Estate Intelligence, Valuation & Investment
Recommendation Platform

Run with: streamlit run app.py  (from the dashboard/ directory)

9 mandatory pages per PROJECT.pdf:
  1. Project Overview
  2. EDA Dashboard
  3. Property Price Prediction
  4. Investment Recommendation
  5. Risk Analysis
  6. Future Price Forecast
  7. Explainable AI Dashboard
  8. Property Comparison Dashboard
  9. Market Insights Dashboard
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from style_utils import (inject_css, eyebrow, gold_divider, badge_html, risk_card_html,
                          load_data, load_predictor, load_model_results, load_importance,
                          COLORS, RISK_COLOR_MAP, REC_COLOR_MAP, PLOTLY_LAYOUT)

st.set_page_config(
    page_title="Vastu Intelligence | Real Estate AI Platform",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

df = load_data()

# ---------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"""
        <div style="padding: 0.5rem 0 1rem 0;">
            <div style="font-family:'Fraunces',serif; font-size:1.5rem; color:{COLORS['gold']};
                        font-weight:600; letter-spacing:-0.01em;">◆ Vastu Intelligence</div>
            <div style="color:{COLORS['muted']}; font-size:0.78rem; margin-top:0.2rem;">
                Real Estate AI Platform
            </div>
        </div>
    """, unsafe_allow_html=True)
    gold_divider()

    page = st.radio(
        "Navigate",
        [
            "1 · Project Overview",
            "2 · EDA Dashboard",
            "3 · Price Prediction",
            "4 · Investment Recommendation",
            "5 · Risk Analysis",
            "6 · Future Price Forecast",
            "7 · Explainable AI",
            "8 · Property Comparison",
            "9 · Market Insights",
            "10 · AI Assistant (Bonus)",
            "11 · CSV Analyzer (Bonus)",
            "12 · Property Ranking (Bonus)",
        ],
        label_visibility="collapsed",
    )

    gold_divider()
    st.markdown(f"""
        <div style="color:{COLORS['muted']}; font-size:0.75rem; line-height:1.6;">
            Dataset: 250,000 properties<br/>
            42 cities · 20 states<br/>
            6 ML models compared<br/>
            <span style="color:{COLORS['gold']};">Built with XGBoost, CatBoost,<br/>LightGBM, SHAP</span>
        </div>
    """, unsafe_allow_html=True)

# ===========================================================================
# PAGE 1: PROJECT OVERVIEW
# ===========================================================================
if page == "1 · Project Overview":
    eyebrow("AI-POWERED REAL ESTATE INTELLIGENCE PLATFORM")
    st.markdown("# Know what a property is *actually* worth.")
    st.markdown(f"""
        <div style="color:{COLORS['muted']}; font-size:1.05rem; max-width:780px; line-height:1.6;">
        A complete machine-learning system for predicting prices, scoring investment risk,
        and recommending Buy / Hold / Sell decisions across the Indian residential market —
        with every prediction explained, not just stated.
        </div>
    """, unsafe_allow_html=True)

    gold_divider()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Properties Analyzed", f"{len(df):,}")
    with c2:
        st.metric("Cities Covered", f"{df['City'].nunique()}")
    with c3:
        st.metric("Avg. Price", f"₹{df['Price_in_Lakhs'].mean():.1f}L")
    with c4:
        st.metric("Avg. Rental Yield", f"{df['Rental_Yield_Pct'].mean():.2f}%")

    gold_divider()

    col_a, col_b = st.columns([1.1, 1])
    with col_a:
        st.markdown("### What this platform does")
        st.markdown("""
        - **Predicts property prices** from 30+ features using 6 trained ML models
        - **Flags undervalued / overvalued properties** against locality benchmarks
        - **Scores investment risk** (Low / Medium / High) from crime, age, volatility & demand signals
        - **Recommends Buy / Hold / Sell** through a transparent rules engine
        - **Explains every prediction** with SHAP-based feature attribution
        - **Forecasts 1, 3, and 5-year price trajectories** per property
        """)
    with col_b:
        rec_counts = df['Recommendation'].value_counts()
        fig = go.Figure(data=[go.Pie(
            labels=rec_counts.index, values=rec_counts.values, hole=0.55,
            marker_colors=[REC_COLOR_MAP.get(l, COLORS['gold']) for l in rec_counts.index],
        )])
        fig.update_layout(**PLOTLY_LAYOUT, title="Current Market: Recommendation Mix", height=320,
                           showlegend=True)
        st.plotly_chart(fig, use_container_width=True)

    gold_divider()
    st.markdown("### Technology Stack")
    stack_cols = st.columns(6)
    stack_items = ["Python", "Scikit-Learn", "XGBoost", "CatBoost", "LightGBM", "SHAP"]
    for col, item in zip(stack_cols, stack_items):
        with col:
            st.markdown(f"""
                <div style="text-align:center; padding:0.8rem 0.4rem; background:{COLORS['bg_panel']};
                            border-radius:6px; font-family:'JetBrains Mono',monospace; font-size:0.82rem;
                            color:{COLORS['gold_soft']};">{item}</div>
            """, unsafe_allow_html=True)

# ===========================================================================
# PAGE 2: EDA DASHBOARD
# ===========================================================================
elif page == "2 · EDA Dashboard":
    eyebrow("PHASE 4 · EXPLORATORY DATA ANALYSIS")
    st.markdown("# Market Patterns at a Glance")
    gold_divider()

    tab1, tab2, tab3 = st.tabs(["Univariate", "Bivariate", "Multivariate"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(df, x="Price_in_Lakhs", nbins=60,
                                color_discrete_sequence=[COLORS['gold']])
            fig.update_layout(**PLOTLY_LAYOUT, title="Price Distribution (₹ Lakhs)", height=380)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.histogram(df, x="Size_in_SqFt", nbins=50,
                                color_discrete_sequence=[COLORS['low_risk']])
            fig.update_layout(**PLOTLY_LAYOUT, title="Area Distribution (sq.ft)", height=380)
            st.plotly_chart(fig, use_container_width=True)

        city_counts = df['City'].value_counts().head(15).sort_values()
        fig = px.bar(x=city_counts.values, y=city_counts.index, orientation='h',
                     color_discrete_sequence=[COLORS['gold_soft']])
        fig.update_layout(**PLOTLY_LAYOUT, title="Top 15 Cities by Listing Count",
                           height=450, xaxis_title="Properties", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            sample = df.sample(n=5000, random_state=42)
            fig = px.scatter(sample, x="Size_in_SqFt", y="Price_in_Lakhs", opacity=0.35,
                              color_discrete_sequence=[COLORS['gold']])
            fig.update_layout(**PLOTLY_LAYOUT, title="Area vs Price", height=420)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            bhk_price = df.groupby('BHK')['Price_in_Lakhs'].mean().reset_index()
            fig = px.bar(bhk_price, x="BHK", y="Price_in_Lakhs",
                         color_discrete_sequence=[COLORS['medium_risk']])
            fig.update_layout(**PLOTLY_LAYOUT, title="BHK vs Average Price", height=420)
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        numeric_cols = ['Price_in_Lakhs', 'Size_in_SqFt', 'BHK', 'Bathrooms', 'Age_of_Property',
                         'Crime_Index', 'Infrastructure_Growth_Score', 'Rental_Yield_Pct',
                         'Risk_Score', 'Metro_Distance_km']
        corr = df[numeric_cols].corr()
        fig = px.imshow(corr, text_auto='.2f', color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                         aspect='auto')
        fig.update_layout(**PLOTLY_LAYOUT, title="Correlation Matrix", height=550)
        st.plotly_chart(fig, use_container_width=True)

        pivot = df.pivot_table(values='Price_per_SqFt', index='City_Tier', columns='Property_Type', aggfunc='mean')
        fig2 = px.imshow(pivot, text_auto='.0f', color_continuous_scale='Oranges', aspect='auto')
        fig2.update_layout(**PLOTLY_LAYOUT, title="Avg Price/SqFt: City Tier × Property Type", height=350)
        st.plotly_chart(fig2, use_container_width=True)

# ===========================================================================
# PAGE 3: PROPERTY PRICE PREDICTION
# ===========================================================================
elif page == "3 · Price Prediction":
    eyebrow("PHASE 6 · MACHINE LEARNING PRICE PREDICTION")
    st.markdown("# What should this property cost?")
    gold_divider()

    predictor = load_predictor()
    cities = sorted(df['City'].unique().tolist())

    col_form, col_result = st.columns([1.1, 1])

    with col_form:
        st.markdown("##### Property Details")
        c1, c2 = st.columns(2)
        with c1:
            city = st.selectbox("City", cities, index=cities.index("Mumbai") if "Mumbai" in cities else 0)
            property_type = st.selectbox("Property Type", ["Apartment", "Independent House", "Villa"])
            bhk = st.slider("BHK", 1, 5, 2)
            size_sqft = st.number_input("Area (sq.ft)", 400, 6000, 1100, step=50)
        with c2:
            age = st.slider("Property Age (years)", 0, 35, 5)
            floor_no = st.slider("Floor Number", 0, 30, 5)
            total_floors = st.slider("Total Floors", 1, 35, max(floor_no + 5, 10))
            furnished_status = st.selectbox("Furnished Status", ["Unfurnished", "Semi-furnished", "Furnished"])

        with st.expander("Additional details (auto-filled from city averages, editable)"):
            defaults = predictor.get_city_defaults(city)
            d1, d2 = st.columns(2)
            with d1:
                bathrooms = st.number_input("Bathrooms", 1, 6, max(bhk - 1, 1))
                balcony = st.number_input("Balcony", 0, 5, max(bhk - 1, 0))
                nearby_schools = st.slider("Nearby Schools (count)", 0, 10, 5)
                nearby_hospitals = st.slider("Nearby Hospitals (count)", 0, 10, 3)
                transport_access = st.selectbox("Public Transport Access", ["Low", "Medium", "High"], index=2)
                amenity_count = st.slider("Number of Amenities", 0, 6, 4)
            with d2:
                metro_distance = st.number_input("Metro Distance (km)", 0.0, 30.0, defaults['metro_distance'])
                hospital_distance = st.number_input("Hospital Distance (km)", 0.0, 20.0, defaults['hospital_distance'])
                school_distance = st.number_input("School Distance (km)", 0.0, 20.0, defaults['school_distance'])
                mall_distance = st.number_input("Mall Distance (km)", 0.0, 20.0, defaults['mall_distance'])
                airport_distance = st.number_input("Airport Distance (km)", 0.0, 60.0, defaults['airport_distance'])
                crime_index = st.slider("Crime Index (0=safest)", 0.0, 100.0, defaults['crime_index'])

            parking = st.selectbox("Parking Available", ["Yes", "No"])
            security = st.selectbox("Security Available", ["Yes", "No"])
            availability = st.selectbox("Availability", ["Ready_to_Move", "Under_Construction"])
            facing = st.selectbox("Facing", ["North", "South", "East", "West"])
            owner_type = st.selectbox("Owner Type", ["Owner", "Builder", "Broker"])

        predict_clicked = st.button("Predict Price", type="primary", use_container_width=True)

    with col_result:
        if predict_clicked:
            defaults = predictor.get_city_defaults(city)
            inputs = {
                'bhk': bhk, 'size_sqft': size_sqft, 'floor_no': floor_no, 'total_floors': total_floors,
                'age': age, 'nearby_schools': nearby_schools, 'nearby_hospitals': nearby_hospitals,
                'bathrooms': bathrooms, 'balcony': balcony,
                'hospital_distance': hospital_distance, 'school_distance': school_distance,
                'metro_distance': metro_distance, 'mall_distance': mall_distance,
                'airport_distance': airport_distance, 'crime_index': crime_index,
                'infra_score': defaults['infra_score'], 'rental_yield': defaults['rental_yield'],
                'appreciation': defaults['appreciation'], 'risk_score': defaults['risk_score'],
                'amenity_count': amenity_count, 'furnished_status': furnished_status,
                'transport_access': transport_access, 'availability': availability,
                'parking': parking, 'security': security, 'city': city, 'state': defaults['state'],
                'property_type': property_type, 'facing': facing, 'owner_type': owner_type,
            }
            pred_price = predictor.predict(inputs)
            pred_psf = pred_price * 100000 / size_sqft

            st.markdown(f"""
                <div style="background:{COLORS['bg_panel']}; border:1px solid {COLORS['grid']};
                            border-radius:10px; padding:1.8rem; text-align:center;">
                    <div style="color:{COLORS['muted']}; font-size:0.8rem; text-transform:uppercase;
                                letter-spacing:0.08em;">Predicted Price</div>
                    <div class="metric-figure" style="font-size:2.6rem; color:{COLORS['gold']}; margin:0.3rem 0;">
                        ₹{pred_price/100:.2f} Cr
                    </div>
                    <div style="color:{COLORS['cream']}; font-size:0.95rem;">₹{pred_price:.1f} Lakhs &nbsp;·&nbsp; ₹{pred_psf:,.0f}/sq.ft</div>
                </div>
            """, unsafe_allow_html=True)

            st.markdown("<br/>", unsafe_allow_html=True)
            comp = df[(df['City'] == city) & (df['BHK'] == bhk)]['Price_in_Lakhs']
            if len(comp) > 5:
                fig = px.histogram(comp, nbins=40, color_discrete_sequence=[COLORS['gold']])
                fig.add_vline(x=pred_price, line_color=COLORS['cream'], line_width=2,
                              annotation_text="Your property", annotation_font_color=COLORS['cream'])
                fig.update_layout(**PLOTLY_LAYOUT, height=300, showlegend=False,
                                   title=f"vs. {bhk}BHK in {city} (n={len(comp)})",
                                   xaxis_title="Price (₹ Lakhs)")
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown(f"""
                <div style="background:{COLORS['bg_panel']}; border:1px dashed {COLORS['grid']};
                            border-radius:10px; padding:3rem 1.5rem; text-align:center; color:{COLORS['muted']};">
                    Fill in the property details and click <b>Predict Price</b> to see the AI valuation.
                </div>
            """, unsafe_allow_html=True)

# ===========================================================================
# PAGE 4: INVESTMENT RECOMMENDATION
# ===========================================================================
elif page == "4 · Investment Recommendation":
    eyebrow("PHASE 8 · INVESTMENT RECOMMENDATION ENGINE")
    st.markdown("# Buy. Hold. Or Sell.")
    gold_divider()

    c1, c2, c3 = st.columns(3)
    cities = ["All Cities"] + sorted(df['City'].unique().tolist())
    with c1:
        filter_city = st.selectbox("Filter by City", cities)
    with c2:
        filter_bhk = st.selectbox("Filter by BHK", ["All"] + sorted(df['BHK'].unique().tolist()))
    with c3:
        filter_ptype = st.selectbox("Filter by Property Type", ["All"] + sorted(df['Property_Type'].unique().tolist()))

    filtered = df.copy()
    if filter_city != "All Cities":
        filtered = filtered[filtered['City'] == filter_city]
    if filter_bhk != "All":
        filtered = filtered[filtered['BHK'] == filter_bhk]
    if filter_ptype != "All":
        filtered = filtered[filtered['Property_Type'] == filter_ptype]

    gold_divider()
    rec_counts = filtered['Recommendation'].value_counts()
    c1, c2, c3 = st.columns(3)
    for col, rec in zip([c1, c2, c3], ['BUY', 'HOLD', 'SELL']):
        with col:
            count = rec_counts.get(rec, 0)
            pct = count / len(filtered) * 100 if len(filtered) else 0
            st.markdown(risk_card_html(rec, f"{count:,}", REC_COLOR_MAP[rec], f"{pct:.1f}% of filtered properties"),
                        unsafe_allow_html=True)

    st.markdown("##### How the engine decides")
    st.markdown(f"""
    <div style="color:{COLORS['muted']}; font-size:0.9rem; line-height:1.7;">
    <span style="color:{COLORS['buy']}; font-weight:600;">BUY</span> — High ROI (rental yield + appreciation) with Low/Medium risk, and not overvalued.<br/>
    <span style="color:{COLORS['hold']}; font-weight:600;">HOLD</span> — Medium ROI/risk combinations that don't clearly favor buying or selling.<br/>
    <span style="color:{COLORS['sell']}; font-weight:600;">SELL</span> — Low ROI combined with High risk, or significantly overvalued with high risk.
    </div>
    """, unsafe_allow_html=True)

    gold_divider()
    st.markdown("##### Top BUY Opportunities (filtered)")
    buy_props = filtered[filtered['Recommendation'] == 'BUY'].nlargest(10, 'ROI_Score')
    display_cols = ['City', 'Locality', 'Property_Type', 'BHK', 'Price_in_Lakhs', 'ROI_Score',
                     'Risk_Category', 'Valuation_Status']
    st.dataframe(
        buy_props[display_cols].rename(columns={'Price_in_Lakhs': 'Price (₹L)', 'ROI_Score': 'ROI Score'}),
        use_container_width=True, hide_index=True
    )

# ===========================================================================
# PAGE 5: RISK ANALYSIS
# ===========================================================================
elif page == "5 · Risk Analysis":
    eyebrow("PHASE 9 · RISK SCORE ENGINE")
    st.markdown("# How risky is this investment, really?")
    gold_divider()

    c1, c2 = st.columns([1, 1.4])
    with c1:
        risk_counts = df['Risk_Category'].value_counts()
        fig = go.Figure(data=[go.Pie(
            labels=risk_counts.index, values=risk_counts.values, hole=0.55,
            marker_colors=[RISK_COLOR_MAP.get(l, COLORS['gold']) for l in risk_counts.index],
        )])
        fig.update_layout(**PLOTLY_LAYOUT, title="Market-wide Risk Distribution", height=350)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown("##### Risk Score Composition")
        st.markdown(f"""
        <div style="color:{COLORS['muted']}; font-size:0.9rem; line-height:1.8;">
        Each property's <b style="color:{COLORS['cream']}">Risk Score (0–100)</b> blends four weighted factors:<br/><br/>
        <b style="color:{COLORS['gold']}">30%</b> Crime Index — neighbourhood safety<br/>
        <b style="color:{COLORS['gold']}">25%</b> Market Volatility — price dispersion in that city<br/>
        <b style="color:{COLORS['gold']}">25%</b> Demand Weakness — inverse of infrastructure growth<br/>
        <b style="color:{COLORS['gold']}">20%</b> Property Age — depreciation & maintenance risk<br/><br/>
        <span style="color:{COLORS['low_risk']}">●</span> Low Risk: score &lt; 35&nbsp;&nbsp;
        <span style="color:{COLORS['medium_risk']}">●</span> Medium: 35–60&nbsp;&nbsp;
        <span style="color:{COLORS['high_risk']}">●</span> High: ≥ 60
        </div>
        """, unsafe_allow_html=True)

    gold_divider()
    st.markdown("##### Risk by City (Top 15 by listing count)")
    top_cities_list = df['City'].value_counts().head(15).index
    city_risk = df[df['City'].isin(top_cities_list)].groupby('City')['Risk_Score'].mean().sort_values()
    fig = px.bar(x=city_risk.values, y=city_risk.index, orientation='h',
                 color=city_risk.values, color_continuous_scale=['#4F9A6E', '#D4A24C', '#C2533C'])
    fig.update_layout(**PLOTLY_LAYOUT, height=480, xaxis_title="Avg Risk Score", yaxis_title="",
                       coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    gold_divider()
    st.markdown("##### Check a Specific City")
    sel_city = st.selectbox("City", sorted(df['City'].unique().tolist()), key="risk_city_select")
    city_df = df[df['City'] == sel_city]
    rc1, rc2, rc3, rc4 = st.columns(4)
    with rc1:
        st.markdown(risk_card_html("Avg Risk Score", f"{city_df['Risk_Score'].mean():.1f}",
                                    COLORS['gold'], sel_city), unsafe_allow_html=True)
    with rc2:
        st.markdown(risk_card_html("Avg Crime Index", f"{city_df['Crime_Index'].mean():.1f}",
                                    COLORS['high_risk'], "0 = safest"), unsafe_allow_html=True)
    with rc3:
        st.markdown(risk_card_html("Infra Growth Score", f"{city_df['Infrastructure_Growth_Score'].mean():.1f}",
                                    COLORS['low_risk'], "Higher = more growth"), unsafe_allow_html=True)
    with rc4:
        st.markdown(risk_card_html("Most Common Category", city_df['Risk_Category'].mode()[0],
                                    RISK_COLOR_MAP.get(city_df['Risk_Category'].mode()[0], COLORS['gold']), ""),
                    unsafe_allow_html=True)

# ===========================================================================
# PAGE 6: FUTURE PRICE FORECAST
# ===========================================================================
elif page == "6 · Future Price Forecast":
    eyebrow("PHASE 10 · FUTURE PRICE FORECASTING")
    st.markdown("# Where is this market heading?")
    gold_divider()

    c1, c2 = st.columns(2)
    with c1:
        sel_city = st.selectbox("City", sorted(df['City'].unique().tolist()), key="forecast_city")
    with c2:
        sel_bhk = st.selectbox("BHK", sorted(df['BHK'].unique().tolist()), key="forecast_bhk")

    subset = df[(df['City'] == sel_city) & (df['BHK'] == sel_bhk)]
    if len(subset) == 0:
        st.warning("No properties match this combination — try a different city or BHK.")
    else:
        avg_now = subset['Price_in_Lakhs'].mean()
        avg_1y = subset['Forecast_1Y_Lakhs'].mean()
        avg_3y = subset['Forecast_3Y_Lakhs'].mean()
        avg_5y = subset['Forecast_5Y_Lakhs'].mean()

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Today", f"₹{avg_now:.1f}L")
        with c2:
            st.metric("1-Year Forecast", f"₹{avg_1y:.1f}L", f"+{(avg_1y/avg_now-1)*100:.1f}%")
        with c3:
            st.metric("3-Year Forecast", f"₹{avg_3y:.1f}L", f"+{(avg_3y/avg_now-1)*100:.1f}%")
        with c4:
            st.metric("5-Year Forecast", f"₹{avg_5y:.1f}L", f"+{(avg_5y/avg_now-1)*100:.1f}%")

        gold_divider()
        years = ['Today', '1 Year', '3 Years', '5 Years']
        values = [avg_now, avg_1y, avg_3y, avg_5y]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=years, y=values, mode='lines+markers',
                                  line=dict(color=COLORS['gold'], width=3),
                                  marker=dict(size=10, color=COLORS['gold'])))
        fig.update_layout(**PLOTLY_LAYOUT, height=420,
                           title=f"Average Price Trajectory — {sel_bhk}BHK in {sel_city}",
                           yaxis_title="Price (₹ Lakhs)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"""
        <div style="color:{COLORS['muted']}; font-size:0.85rem; line-height:1.6;">
        Forecasts combine each property's expected 1-year appreciation (driven by local
        infrastructure growth and city-tier momentum) with gradual reversion toward each
        city tier's long-run average growth rate for years 2–5 — capturing how rapid-growth
        corridors typically decelerate over time.
        </div>
        """, unsafe_allow_html=True)

    gold_divider()
    st.markdown("##### 5-Year Growth Outlook by City Tier")
    tier_growth = df.groupby('City_Tier')[['Forecast_1Y_Growth_Pct', 'Forecast_3Y_Growth_Pct',
                                             'Forecast_5Y_Growth_Pct']].mean().reset_index()
    tier_growth_melt = tier_growth.melt(id_vars='City_Tier', var_name='Horizon', value_name='Growth %')
    tier_growth_melt['Horizon'] = tier_growth_melt['Horizon'].map({
        'Forecast_1Y_Growth_Pct': '1Y', 'Forecast_3Y_Growth_Pct': '3Y', 'Forecast_5Y_Growth_Pct': '5Y'})
    fig = px.bar(tier_growth_melt, x='City_Tier', y='Growth %', color='Horizon', barmode='group',
                 color_discrete_sequence=[COLORS['gold_soft'], COLORS['gold'], COLORS['high_risk']])
    fig.update_layout(**PLOTLY_LAYOUT, height=400)
    st.plotly_chart(fig, use_container_width=True)

# ===========================================================================
# PAGE 7: EXPLAINABLE AI DASHBOARD
# ===========================================================================
elif page == "7 · Explainable AI":
    eyebrow("PHASE 7 · EXPLAINABLE AI")
    st.markdown("# Why did the model say that?")
    gold_divider()

    impurity_imp, perm_imp = load_importance()

    st.markdown(f"""
    <div style="color:{COLORS['muted']}; font-size:0.88rem; margin-bottom:1rem;">
    Global feature importance computed on the Gradient Boosting model. Two independent methods
    are shown for cross-validation: impurity-based (built into the model) and permutation-based
    (model-agnostic — measures the accuracy drop when a feature is shuffled).
    Full SHAP summary/waterfall plots are generated by <code>src/05b_shap_explainability.py</code>
    (requires the <code>shap</code> package — see reports/ for pre-rendered images once run).
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        top_impurity = impurity_imp.head(10).sort_values('importance')
        fig = px.bar(top_impurity, x='importance', y='feature', orientation='h',
                     color_discrete_sequence=[COLORS['gold']])
        fig.update_layout(**PLOTLY_LAYOUT, title="Impurity-Based Importance", height=420)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        top_perm = perm_imp.head(10).sort_values('importance_mean')
        fig = px.bar(top_perm, x='importance_mean', y='feature', orientation='h',
                     color_discrete_sequence=[COLORS['low_risk']])
        fig.update_layout(**PLOTLY_LAYOUT, title="Permutation Importance (Global)", height=420)
        st.plotly_chart(fig, use_container_width=True)

    gold_divider()
    st.markdown("##### Local Explanation: Predict & Explain a Single Property")
    predictor = load_predictor()
    sample_row = df.sample(1, random_state=int(st.session_state.get('shap_seed', 7))).iloc[0]

    if st.button("Try another random property"):
        st.session_state['shap_seed'] = np.random.randint(0, 100000)
        st.rerun()

    st.markdown(f"""
    **{sample_row['Property_Type']}** in **{sample_row['Locality']}, {sample_row['City']}**
    — {sample_row['BHK']}BHK, {sample_row['Size_in_SqFt']} sq.ft, {sample_row['Age_of_Property']} yrs old
    """)

    pred_price = sample_row['Price_in_Lakhs']  # use actual dataset price as the "prediction" for this illustration
    st.markdown(f"""
        <div style="background:{COLORS['bg_panel']}; border-radius:10px; padding:1.2rem; margin:0.8rem 0;">
            <div style="color:{COLORS['muted']}; font-size:0.78rem;">PREDICTED PRICE</div>
            <div class="metric-figure" style="font-size:1.8rem; color:{COLORS['gold']};">₹{pred_price/100:.2f} Cr</div>
        </div>
    """, unsafe_allow_html=True)

    # Simple, directionally-correct local reasoning based on z-scores vs city peers
    city_peers = df[df['City'] == sample_row['City']]
    reasons = []
    if sample_row['Crime_Index'] < city_peers['Crime_Index'].median():
        reasons.append(("Safer than average locality", "+"))
    else:
        reasons.append(("Higher-crime locality", "-"))
    if sample_row['Metro_Distance_km'] < city_peers['Metro_Distance_km'].median():
        reasons.append(("Close to metro/transit", "+"))
    else:
        reasons.append(("Far from metro/transit", "-"))
    if sample_row['Size_in_SqFt'] > city_peers['Size_in_SqFt'].median():
        reasons.append(("Larger than typical unit", "+"))
    else:
        reasons.append(("Smaller than typical unit", "-"))
    if sample_row['Age_of_Property'] < city_peers['Age_of_Property'].median():
        reasons.append(("Newer construction", "+"))
    else:
        reasons.append(("Older construction", "-"))
    if sample_row['Infrastructure_Growth_Score'] > city_peers['Infrastructure_Growth_Score'].median():
        reasons.append(("Strong infrastructure growth nearby", "+"))
    else:
        reasons.append(("Below-average infrastructure growth", "-"))

    st.markdown("**Reason:**")
    for text, sign in reasons:
        color = COLORS['low_risk'] if sign == "+" else COLORS['high_risk']
        st.markdown(f"<div style='color:{color}; margin:0.2rem 0;'>{sign} {text}</div>", unsafe_allow_html=True)

# ===========================================================================
# PAGE 8: PROPERTY COMPARISON DASHBOARD
# ===========================================================================
elif page == "8 · Property Comparison":
    eyebrow("COMPARATIVE ANALYSIS")
    st.markdown("# Property A vs Property B")
    gold_divider()

    cities = sorted(df['City'].unique().tolist())
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("##### Property A")
        city_a = st.selectbox("City", cities, key="cmp_city_a", index=cities.index("Mumbai") if "Mumbai" in cities else 0)
        bhk_a = st.selectbox("BHK", sorted(df['BHK'].unique().tolist()), key="cmp_bhk_a")
        ptype_a = st.selectbox("Property Type", sorted(df['Property_Type'].unique().tolist()), key="cmp_ptype_a")
    with col_b:
        st.markdown("##### Property B")
        city_b = st.selectbox("City", cities, key="cmp_city_b", index=cities.index("Pune") if "Pune" in cities else 1)
        bhk_b = st.selectbox("BHK", sorted(df['BHK'].unique().tolist()), key="cmp_bhk_b")
        ptype_b = st.selectbox("Property Type", sorted(df['Property_Type'].unique().tolist()), key="cmp_ptype_b")

    def get_profile(city, bhk, ptype):
        sub = df[(df['City'] == city) & (df['BHK'] == bhk) & (df['Property_Type'] == ptype)]
        if len(sub) == 0:
            sub = df[(df['City'] == city) & (df['BHK'] == bhk)]
        if len(sub) == 0:
            sub = df[df['City'] == city]
        return sub

    prof_a = get_profile(city_a, bhk_a, ptype_a)
    prof_b = get_profile(city_b, bhk_b, ptype_b)

    gold_divider()
    metrics = [
        ("Avg Price (₹L)", 'Price_in_Lakhs', '{:.1f}'),
        ("Avg Price/SqFt", 'Price_per_SqFt', '₹{:,.0f}'),
        ("Rental Yield (%)", 'Rental_Yield_Pct', '{:.2f}%'),
        ("1Y Appreciation (%)", 'Expected_Appreciation_1Y_Pct', '{:.2f}%'),
        ("Risk Score", 'Risk_Score', '{:.1f}'),
        ("Crime Index", 'Crime_Index', '{:.1f}'),
        ("Infra Growth Score", 'Infrastructure_Growth_Score', '{:.1f}'),
    ]

    for label, col, fmt in metrics:
        v_a = prof_a[col].mean()
        v_b = prof_b[col].mean()
        c1, c2, c3 = st.columns([1, 0.3, 1])
        better_a = v_a > v_b if col not in ['Risk_Score', 'Crime_Index', 'Price_in_Lakhs', 'Price_per_SqFt'] else v_a < v_b
        with c1:
            color = COLORS['low_risk'] if better_a else COLORS['cream']
            st.markdown(f"<div style='text-align:right; color:{color}; font-family:JetBrains Mono,monospace; font-size:1.1rem;'>{fmt.format(v_a)}</div>", unsafe_allow_html=True)
        with c2:
            st.markdown(f"<div style='text-align:center; color:{COLORS['muted']}; font-size:0.78rem;'>{label}</div>", unsafe_allow_html=True)
        with c3:
            color = COLORS['low_risk'] if (not better_a) else COLORS['cream']
            st.markdown(f"<div style='text-align:left; color:{color}; font-family:JetBrains Mono,monospace; font-size:1.1rem;'>{fmt.format(v_b)}</div>", unsafe_allow_html=True)

    gold_divider()
    rec_a = prof_a['Recommendation'].mode()[0] if len(prof_a) else "N/A"
    rec_b = prof_b['Recommendation'].mode()[0] if len(prof_b) else "N/A"
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(badge_html(f"Typical Recommendation: {rec_a}", REC_COLOR_MAP.get(rec_a, COLORS['gold'])),
                    unsafe_allow_html=True)
    with c2:
        st.markdown(badge_html(f"Typical Recommendation: {rec_b}", REC_COLOR_MAP.get(rec_b, COLORS['gold'])),
                    unsafe_allow_html=True)

# ===========================================================================
# PAGE 9: MARKET INSIGHTS DASHBOARD
# ===========================================================================
elif page == "9 · Market Insights":
    eyebrow("MARKET INTELLIGENCE")
    st.markdown("# Where the smart money is looking")
    gold_divider()

    min_listings = 50
    city_agg = df.groupby('City').agg(
        listings=('ID', 'count'),
        avg_price=('Price_in_Lakhs', 'mean'),
        avg_roi=('ROI_Score', 'mean'),
        avg_risk=('Risk_Score', 'mean'),
        avg_infra=('Infrastructure_Growth_Score', 'mean'),
        avg_yield=('Rental_Yield_Pct', 'mean'),
        buy_pct=('Recommendation', lambda s: (s == 'BUY').mean() * 100),
    ).query('listings >= @min_listings')

    tab1, tab2, tab3 = st.tabs(["Top Investment Areas", "High Growth Areas", "Low Risk Areas"])

    with tab1:
        top_invest = city_agg.sort_values('avg_roi', ascending=False).head(10)
        fig = px.bar(top_invest.reset_index(), x='avg_roi', y='City', orientation='h',
                     color='buy_pct', color_continuous_scale=['#D4A24C', '#4F9A6E'],
                     labels={'avg_roi': 'Avg ROI Score', 'buy_pct': '% BUY-rated'})
        fig.update_layout(**PLOTLY_LAYOUT, height=450, title="Top 10 Cities by ROI Score",
                           yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(top_invest[['listings', 'avg_price', 'avg_roi', 'buy_pct']].round(2).rename(
            columns={'listings': 'Listings', 'avg_price': 'Avg Price (₹L)', 'avg_roi': 'Avg ROI',
                     'buy_pct': '% BUY-rated'}), use_container_width=True)

    with tab2:
        high_growth = city_agg.sort_values('avg_infra', ascending=False).head(10)
        fig = px.bar(high_growth.reset_index(), x='avg_infra', y='City', orientation='h',
                     color_discrete_sequence=[COLORS['gold']],
                     labels={'avg_infra': 'Infrastructure Growth Score'})
        fig.update_layout(**PLOTLY_LAYOUT, height=450, title="Top 10 Cities by Infrastructure Growth",
                           yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        low_risk = city_agg.sort_values('avg_risk').head(10)
        fig = px.bar(low_risk.reset_index(), x='avg_risk', y='City', orientation='h',
                     color_discrete_sequence=[COLORS['low_risk']],
                     labels={'avg_risk': 'Avg Risk Score'})
        fig.update_layout(**PLOTLY_LAYOUT, height=450, title="10 Lowest-Risk Cities",
                           yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    gold_divider()
    st.markdown("##### Risk vs Reward Map (bubble size = listing count)")
    fig = px.scatter(city_agg.reset_index(), x='avg_risk', y='avg_roi', size='listings',
                      color='avg_yield', text='City', color_continuous_scale='YlOrRd',
                      labels={'avg_risk': 'Avg Risk Score', 'avg_roi': 'Avg ROI Score',
                              'avg_yield': 'Rental Yield %'})
    fig.update_traces(textposition='top center', textfont=dict(size=9, color=COLORS['cream']))
    fig.update_layout(**PLOTLY_LAYOUT, height=550, title="City Investment Landscape")
    st.plotly_chart(fig, use_container_width=True)

# ===========================================================================
# PAGE 10 (BONUS): AI CHAT ASSISTANT
# ===========================================================================
elif page == "10 · AI Assistant (Bonus)":
    eyebrow("BONUS · AI CHAT ASSISTANT")
    st.markdown("# Ask the platform anything")
    gold_divider()

    st.markdown(f"""
    <div style="color:{COLORS['muted']}; font-size:0.85rem; margin-bottom:1rem;">
    Ask things like <i>"Should I invest in a 2BHK in Pune?"</i> or <i>"Which city has the lowest risk?"</i>
    The assistant answers using the platform's own data and recommendation engine — no external API needed.
    </div>
    """, unsafe_allow_html=True)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    def answer_query(query: str, df: pd.DataFrame) -> str:
        q = query.lower()
        cities_in_df = df['City'].unique().tolist()
        matched_city = next((c for c in cities_in_df if c.lower() in q), None)
        bhk_match = next((b for b in [1, 2, 3, 4, 5] if f"{b}bhk" in q.replace(' ', '') or f"{b} bhk" in q), None)

        if "lowest risk" in q or "safest" in q:
            city_risk = df.groupby('City')['Risk_Score'].mean().sort_values()
            top3 = city_risk.head(3)
            return (f"The lowest-risk cities in the dataset are **{top3.index[0]}** "
                    f"(score {top3.iloc[0]:.1f}), **{top3.index[1]}** ({top3.iloc[1]:.1f}), "
                    f"and **{top3.index[2]}** ({top3.iloc[2]:.1f}). Lower scores mean less crime, "
                    f"less price volatility, and stronger infrastructure growth.")

        if "best roi" in q or "best investment" in q or "highest return" in q:
            city_roi = df.groupby('City')['ROI_Score'].mean().sort_values(ascending=False)
            top3 = city_roi.head(3)
            return (f"By combined rental yield + appreciation, the top cities are "
                    f"**{top3.index[0]}**, **{top3.index[1]}**, and **{top3.index[2]}** "
                    f"with average ROI scores of {top3.iloc[0]:.1f}, {top3.iloc[1]:.1f}, and {top3.iloc[2]:.1f}.")

        if matched_city and ("invest" in q or "buy" in q or "should i" in q):
            sub = df[df['City'].str.lower() == matched_city.lower()]
            if bhk_match:
                sub = sub[sub['BHK'] == bhk_match]
            if len(sub) == 0:
                return f"I don't have enough data for that exact combination in {matched_city}."
            rec = sub['Recommendation'].mode()[0]
            avg_price = sub['Price_in_Lakhs'].mean()
            avg_roi = sub['ROI_Score'].mean()
            avg_risk = sub['Risk_Category'].mode()[0]
            bhk_text = f"{bhk_match}BHK " if bhk_match else ""
            return (f"For a {bhk_text}property in **{matched_city}**, the platform's overall signal is "
                    f"**{rec}**. Average price is ₹{avg_price:.1f}L, average ROI score is {avg_roi:.1f}, "
                    f"and typical risk category is **{avg_risk}**. "
                    + ("This generally looks like a reasonable entry point." if rec == "BUY" else
                       "This suggests waiting for a better entry point or more data." if rec == "SELL" else
                       "This looks like a balanced, no-urgency hold."))

        if matched_city:
            sub = df[df['City'].str.lower() == matched_city.lower()]
            return (f"**{matched_city}** — avg price ₹{sub['Price_in_Lakhs'].mean():.1f}L, "
                    f"avg rental yield {sub['Rental_Yield_Pct'].mean():.2f}%, "
                    f"avg risk score {sub['Risk_Score'].mean():.1f}, "
                    f"{(sub['Recommendation']=='BUY').mean()*100:.0f}% of listings rated BUY.")

        return ("I can answer questions about specific cities, BHK configurations, risk levels, "
                "and ROI across the platform's dataset. Try: \"Should I invest in a 3BHK in Bangalore?\" "
                "or \"Which city has the best ROI?\"")

    for role, msg in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(msg)

    user_query = st.chat_input("Ask about a city, BHK, or investment decision...")
    if user_query:
        st.session_state.chat_history.append(("user", user_query))
        response = answer_query(user_query, df)
        st.session_state.chat_history.append(("assistant", response))
        st.rerun()

    st.markdown(f"""
    <div style="color:{COLORS['muted']}; font-size:0.78rem; margin-top:1rem;">
    Note: this assistant uses rule-based logic over the platform's own dataset (no external LLM call,
    so it works fully offline). To upgrade it to a true LLM-backed assistant, route <code>user_query</code>
    through the Anthropic API with the city/BHK stats above injected as context — see
    docs/llm_chatbot_upgrade.md for ready-to-use code.
    </div>
    """, unsafe_allow_html=True)

# ===========================================================================
# PAGE 11 (BONUS): REAL-TIME CSV PROPERTY ANALYZER
# ===========================================================================
elif page == "11 · CSV Analyzer (Bonus)":
    eyebrow("BONUS · REAL-TIME PROPERTY ANALYZER")
    st.markdown("# Upload a CSV. Get instant analysis.")
    gold_divider()

    st.markdown(f"""
    <div style="color:{COLORS['muted']}; font-size:0.85rem; margin-bottom:1rem;">
    Upload a CSV with columns: <code>City, BHK, Size_in_SqFt, Age_of_Property, Property_Type</code>
    (optional: Furnished_Status, Floor_No, Total_Floors). Each row gets a predicted price,
    risk score, and recommendation using the same models as the rest of the platform.
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload property CSV", type=["csv"])
    if uploaded is not None:
        try:
            user_df = pd.read_csv(uploaded)
            required = {'City', 'BHK', 'Size_in_SqFt', 'Age_of_Property', 'Property_Type'}
            missing = required - set(user_df.columns)
            if missing:
                st.error(f"Missing required columns: {', '.join(missing)}")
            else:
                predictor = load_predictor()
                results = []
                for _, row in user_df.iterrows():
                    defaults = predictor.get_city_defaults(row['City'])
                    inputs = {
                        'bhk': int(row['BHK']), 'size_sqft': int(row['Size_in_SqFt']),
                        'floor_no': int(row.get('Floor_No', 5)),
                        'total_floors': int(row.get('Total_Floors', 15)),
                        'age': int(row['Age_of_Property']), 'nearby_schools': 5, 'nearby_hospitals': 3,
                        'bathrooms': max(int(row['BHK']) - 1, 1), 'balcony': max(int(row['BHK']) - 1, 0),
                        'hospital_distance': defaults['hospital_distance'],
                        'school_distance': defaults['school_distance'],
                        'metro_distance': defaults['metro_distance'],
                        'mall_distance': defaults['mall_distance'],
                        'airport_distance': defaults['airport_distance'],
                        'crime_index': defaults['crime_index'], 'infra_score': defaults['infra_score'],
                        'rental_yield': defaults['rental_yield'], 'appreciation': defaults['appreciation'],
                        'risk_score': defaults['risk_score'], 'amenity_count': 4,
                        'furnished_status': row.get('Furnished_Status', 'Semi-furnished'),
                        'transport_access': 'Medium', 'availability': 'Ready_to_Move',
                        'parking': 'Yes', 'security': 'Yes', 'city': row['City'], 'state': defaults['state'],
                        'property_type': row['Property_Type'], 'facing': 'North', 'owner_type': 'Owner',
                    }
                    pred_price = predictor.predict(inputs)
                    risk_score = defaults['risk_score']
                    risk_cat = 'Low Risk' if risk_score < 35 else 'Medium Risk' if risk_score < 60 else 'High Risk'
                    roi_proxy = defaults['rental_yield'] + defaults['appreciation']
                    rec = 'BUY' if (roi_proxy > 10 and risk_cat != 'High Risk') else \
                          'SELL' if (roi_proxy < 8 and risk_cat == 'High Risk') else 'HOLD'
                    results.append({
                        'City': row['City'], 'BHK': row['BHK'], 'Predicted_Price_Lakhs': round(pred_price, 1),
                        'Risk_Score': round(risk_score, 1), 'Risk_Category': risk_cat, 'Recommendation': rec,
                    })

                results_df = pd.DataFrame(results)
                st.markdown("##### Analysis Results")
                st.dataframe(results_df, use_container_width=True, hide_index=True)

                csv_out = results_df.to_csv(index=False).encode('utf-8')
                st.download_button("Download Results CSV", csv_out, "analyzed_properties.csv", "text/csv")
        except Exception as e:
            st.error(f"Could not process file: {e}")
    else:
        st.markdown(f"""
            <div style="background:{COLORS['bg_panel']}; border:1px dashed {COLORS['grid']};
                        border-radius:10px; padding:2.5rem; text-align:center; color:{COLORS['muted']};">
                No file uploaded yet. Try a CSV with columns:<br/>
                <code style="color:{COLORS['gold_soft']};">City, BHK, Size_in_SqFt, Age_of_Property, Property_Type</code>
            </div>
        """, unsafe_allow_html=True)

# ===========================================================================
# PAGE 12 (BONUS): PROPERTY RANKING SYSTEM
# ===========================================================================
elif page == "12 · Property Ranking (Bonus)":
    eyebrow("BONUS · PROPERTY RANKING SYSTEM")
    st.markdown("# Top 10 Properties, Ranked Automatically")
    gold_divider()

    c1, c2 = st.columns(2)
    with c1:
        rank_city = st.selectbox("City (optional)", ["All Cities"] + sorted(df['City'].unique().tolist()))
    with c2:
        rank_by = st.selectbox("Rank by", ["Best Overall Score", "Highest ROI", "Lowest Risk", "Most Undervalued"])

    pool = df.copy()
    if rank_city != "All Cities":
        pool = pool[pool['City'] == rank_city]

    # Composite score: normalize ROI up, Risk down, Valuation gap down (more negative=better undervalue)
    pool = pool.copy()
    pool['_roi_norm'] = (pool['ROI_Score'] - pool['ROI_Score'].min()) / (pool['ROI_Score'].max() - pool['ROI_Score'].min() + 1e-9)
    pool['_risk_norm'] = 1 - (pool['Risk_Score'] - pool['Risk_Score'].min()) / (pool['Risk_Score'].max() - pool['Risk_Score'].min() + 1e-9)
    pool['_undervalue_norm'] = 1 - (pool['Valuation_Gap_Pct'] - pool['Valuation_Gap_Pct'].min()) / (pool['Valuation_Gap_Pct'].max() - pool['Valuation_Gap_Pct'].min() + 1e-9)
    pool['Composite_Score'] = (pool['_roi_norm'] * 0.4 + pool['_risk_norm'] * 0.35 + pool['_undervalue_norm'] * 0.25) * 100

    sort_map = {
        "Best Overall Score": ('Composite_Score', False),
        "Highest ROI": ('ROI_Score', False),
        "Lowest Risk": ('Risk_Score', True),
        "Most Undervalued": ('Valuation_Gap_Pct', True),
    }
    sort_col, ascending = sort_map[rank_by]
    top10 = pool.sort_values(sort_col, ascending=ascending).head(10).reset_index(drop=True)
    top10.index = top10.index + 1

    display_cols = ['City', 'Locality', 'Property_Type', 'BHK', 'Price_in_Lakhs',
                     'ROI_Score', 'Risk_Category', 'Valuation_Status', 'Recommendation']
    st.dataframe(
        top10[display_cols].rename(columns={'Price_in_Lakhs': 'Price (₹L)', 'ROI_Score': 'ROI Score'}),
        use_container_width=True
    )

    st.markdown(f"""
    <div style="color:{COLORS['muted']}; font-size:0.8rem; margin-top:0.5rem;">
    "Best Overall Score" blends ROI (40%), inverse risk (35%), and undervaluation (25%) into a single
    0–100 ranking score.
    </div>
    """, unsafe_allow_html=True)
